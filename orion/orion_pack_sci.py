"""Export a lossless tiled 32-bit SCI extension and verify it against the mosaic."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np


def sum_words(stream, length, value=0):
    while length:
        data = stream.read(min(length, 16 * 1024**2))
        if len(data) == 0 or len(data) % 4:
            raise ValueError('Truncated or misaligned FITS checksum span')
        value += int(np.frombuffer(data, dtype='>u4').sum(dtype=np.uint64))
        while value >> 32:
            value = (value & 0xffffffff) + (value >> 32)
        length -= len(data)
    return value


def verify(source, packed, rows_per_tile):
    with fits.open(source, memmap=True) as mosaic, fits.open(packed, memmap=True) as result, fits.open(
        packed, disable_image_compression=True, memmap=True
    ) as raw:
        assert len(result) == 2 and result[0].header['NAXIS'] == 0
        science, decoded, compressed = mosaic['SCI'], result['SCI'], raw['SCI']
        h = compressed.header
        assert science.header['BITPIX'] == decoded.header['BITPIX'] == h['ZBITPIX'] == -32
        assert h['ZCMPTYPE'] == 'GZIP_2' and 'ZSCALE' not in compressed.columns.names
        assert science.shape == decoded.shape
        assert h['ZTILE1'] == science.shape[1] and h['ZTILE2'] == rows_per_tile
        assert science.shape[0] % rows_per_tile == 0
        assert dict(WCS(science.header).to_header()) == dict(WCS(decoded.header).to_header())
        for key in ('BUNIT','FILTER','DQMASK','GOODWGT','SPLNSKY','SKYDAMP','PROGRAM'):
            assert science.header[key] == decoded.header[key]
        loc = compressed.fileinfo()
        with packed.open('rb') as stream:
            stream.seek(loc['datLoc'])
            data_sum = sum_words(stream, loc['datSpan'])
            assert data_sum == int(h['DATASUM'])
            stream.seek(loc['hdrLoc'])
            assert sum_words(stream, loc['datLoc']-loc['hdrLoc'], data_sum) == 0xffffffff
        print('FITS checksums, WCS, compression and BITPIX verified', flush=True)
        chunk_rows = 8 * rows_per_tile
        for row in range(0, science.shape[0], chunk_rows):
            selection = slice(row, row+chunk_rows)
            a = science.data[selection]
            b = np.asarray(decoded.section[selection, :], dtype='>f4')
            undefined = np.isnan(a)
            if not np.array_equal(undefined, np.isnan(b)):
                raise ValueError(f'Science coverage changed at row {row}')
            if np.any((a.view('>u4') != b.view('>u4')) & ~undefined):
                raise ValueError(f'Science pixel values changed at row {row}')
            if row % (64 * chunk_rows) == 0:
                print(f'Compared SCI pixels through row {min(row+chunk_rows, science.shape[0])}',
                      flush=True)
        return list(science.shape)


def pack(band):
    name = band.lower()
    source = Path(f'orion_{name}_stack.fits')
    description = json.loads(Path('stack_report.json').read_text())
    assert Path(description['product']).resolve() == source.resolve()
    assert description['bytes'] == source.stat().st_size
    output = Path(f'orion_{name}_sci.fits.fz')
    stage = output.with_suffix('.primary.tmp')
    temporary = output.with_suffix('.packing.tmp')
    report = output.with_suffix('.json')
    with fits.open(source, memmap=True) as mosaic:
        sci = mosaic['SCI']
        assert sci is mosaic[0] and sci.header['BITPIX'] == -32 and sci.header['FILTER'] == band
        height, width = sci.shape
        info = sci.fileinfo()
        stage_bytes = info['datLoc'] + info['datSpan']
        assert info['hdrLoc'] == 0
    # Entire tiles avoid partial-edge behavior in older FITS readers.
    rows_per_tile = next(rows for rows in range(18, 0, -1) if height % rows == 0)
    if output.is_file() and report.is_file():
        published = json.loads(report.read_text())
        if published['source_mtime_ns'] == source.stat().st_mtime_ns and published['bytes'] == output.stat().st_size:
            print('LOSSLESS SCI VERIFIED', published, flush=True)
            return
    temporary.unlink(missing_ok=True)
    try:
        with source.open('rb') as inp, stage.open('wb') as out:
            remaining = stage_bytes
            while remaining:
                data = inp.read(min(remaining, 16*1024**2))
                if not data:
                    raise ValueError('Truncated SCI plane')
                out.write(data)
                remaining -= len(data)
        print(f'Staged {stage_bytes} SCI bytes', flush=True)
        fpack = Path.home()/'.conda/envs/stenv/bin/fpack'
        subprocess.run([fpack,'-g2','-q','0','-t',f'{width},{rows_per_tile}','-O',temporary,stage],check=True)
    finally:
        stage.unlink(missing_ok=True)
    print('Packed SCI', temporary.stat().st_size, 'bytes',flush=True)
    shape = verify(source, temporary, rows_per_tile)
    with temporary.open('rb') as stream:
        md5 = hashlib.file_digest(stream, 'md5').hexdigest()
    record = dict(band=band, file=str(output.resolve()), bytes=temporary.stat().st_size, md5=md5,
                  shape=shape, bitpix=-32, tile_shape=[rows_per_tile,width],
                  source_mtime_ns=source.stat().st_mtime_ns)
    temporary.replace(output)
    report_tmp = report.with_suffix('.json.tmp')
    report_tmp.write_text(json.dumps(record,indent=2)+'\n')
    report_tmp.replace(report)
    print('LOSSLESS SCI VERIFIED',record,flush=True)


if __name__ == '__main__':
    pack(sys.argv[1].upper())
