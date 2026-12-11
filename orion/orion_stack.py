"""Build the Orion mosaic with exposure-relative sky splines and an untouched sky zero point."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import asdf
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS

from ngc300_astrometry import fit_near_archive
from ngc300_relative_background import measure_overlaps
from ngc300_spline_background import fit_splines, map_detector, NX, NY, X_KNOTS, Y_KNOTS, sky_surface
from ngc300_vertical_core import DQ_BITS, footprint_bounds, reduce_tiles, resample_tile
from stack_six_bands import common_grid, science_scale

CENTER = (83.82, -5.3875)
BAND = os.environ.get("ORION_BAND", "F062")
WORKERS = int(os.environ.get('SLURM_CPUS_PER_TASK', 12))
FORK = multiprocessing.get_context('fork')
TILE_JOBS = 12
SLABS = 8
SCALE = .110
PLANES = [
    ('science', 'SCI', '>f4', 'MJy/sr'),
    ('err', 'ERR', '>f4', 'MJy/sr'),
    ('count', 'NINPUT', '>i2', None),
    ('reject', 'NREJECT', '>i2', None),
    ('exposure', 'EXPTIME', '>f8', 's'),
]


def save(path, object_data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(object_data, indent=2) + '\n')
    temp.replace(path)


def gaia():
    if Path('gaia.ecsv').exists():
        return
    from astroquery.gaia import Gaia
    Gaia.ROW_LIMIT = -1
    query = f"""SELECT source_id, ra, dec, pmra, pmdec, ref_epoch, phot_g_mean_mag
        FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),
        CIRCLE('ICRS',{CENTER[0]},{CENTER[1]},1.7)) AND phot_g_mean_mag<20
        AND pmra IS NOT NULL AND pmdec IS NOT NULL AND ruwe<1.4"""
    result = Gaia.launch_job_async(query).get_results()
    if len(result) < 1000:
        raise ValueError('Gaia query did not return sufficient catalog entries')
    result.write('gaia.tmp.ecsv', overwrite=True)
    Path('gaia.tmp.ecsv').replace('gaia.ecsv')
    print(f'Gaia DR3 sources {len(result)}', flush=True)


def prepare(entry):
    path = Path(entry['file']).resolve()
    place = Path('registration') / path.stem
    place.mkdir(parents=True, exist_ok=True)
    result = place / 'registration.json'
    signature = f'{path.stat().st_size}:{path.stat().st_mtime_ns}'
    if result.exists():
        data = json.loads(result.read_text())
        if data['signature'] == signature:
            return data
    with asdf.open(path, validate_checksums=True) as hdus:
        image = hdus['roman']
        meta = image['meta']
        assert str(meta['instrument']['optical_element']) == BAND
        assert str(meta['instrument']['detector']).upper() == entry['detector'].upper()
        assert abs(float(meta['exposure']['exposure_time']) - entry['duration']) < .01
        science = np.asarray(image['data'], dtype=np.float32)
        shape = science.shape
        scale = science_scale(image)
        archive = copy.deepcopy(meta['wcs'])
        lon, lat = archive((shape[1]-1)/2, (shape[0]-1)/2)
        nearby = ((np.asarray(CATALOG['ra']) - lon)**2 + (np.asarray(CATALOG['dec']) - lat)**2) < .25**2
        bad = ((np.asarray(image['dq']) & DQ_BITS) != 0) | ~np.isfinite(science)
        try:
            aligned, _, _, astrometry = fit_near_archive(
                science * scale, bad, archive, Time(meta['exposure']['start_time']), CATALOG[nearby])
        except (RuntimeError, ValueError) as error:
            aligned, astrometry = archive, dict(reference='Archive GWCS', reason=str(error))
        context = str(meta.get('ref_file', {}).get('crds', {}).get('context', ''))
    wcs_file = place / 'aligned.asdf'
    asdf.AsdfFile({'wcs': aligned}).write_to(place / '.aligned.tmp')
    (place / '.aligned.tmp').replace(wcs_file)
    record = dict(path=str(path), shape=list(shape), scale=scale, filter=BAND,
                  detector=entry['detector'], exposure_time=entry['duration'], astrometry=astrometry,
                  signature=signature, crds_context=context, aligned_wcs=str(wcs_file.resolve()),
                  sky_mjysr=0., min_good_weight=.25)
    save(result, record)
    return record


def mosaic_grid(records):
    reference_path = os.environ.get('ORION_REFERENCE_GRID')
    if not reference_path:
        wcs, shape, scale = common_grid(records, pixel_scale=SCALE, max_pixels=6_500_000_000)
        return wcs, shape, scale, [0, 0]
    reference = json.loads(Path(reference_path).read_text())
    wcs = WCS(reference['wcs_header'])
    height, width = reference['shape']
    limits = [np.array([0, 0]), np.array([width, height])]
    for record in records:
        h, w = record['shape']
        sx = np.linspace(-.5, w-.5, 257)
        sy = np.linspace(-.5, h-.5, 257)
        x = np.r_[sx, sx, np.full(257, -.5), np.full(257, w-.5)]
        y = np.r_[np.full(257, -.5), np.full(257, h-.5), sy, sy]
        ra, dec = record['wcs'](x, y, with_bounding_box=False)
        ox, oy = wcs.all_world2pix(ra, dec, 0)
        low = np.floor([ox.min(), oy.min()]).astype(int)-2
        high = np.ceil([ox.max(), oy.max()]).astype(int)+3
        limits[0] = np.minimum(limits[0], low)
        limits[1] = np.maximum(limits[1], high)
    low, high = limits
    wcs.wcs.crpix -= low
    width, height = (high-low).tolist()
    if width*height > 6_500_000_000:
        raise ValueError(f'Unexpected union-grid size: {width} × {height}')
    return wcs, (height,width), float(reference['pixel_scale_arcsec']), low.tolist()


def grid():
    global CATALOG
    CATALOG = Table.read('gaia.ecsv')
    entries = json.loads(Path(f'orion_{BAND.lower()}_manifest.json').read_text())
    assert len(entries) == 432
    pending = {entry['file']: entry for entry in entries}
    active = set()
    records = []
    deadline = time.monotonic() + 5400
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=FORK) as pool:
        while pending or active:
            if time.monotonic() > deadline:
                raise RuntimeError(f'Input preparation timed out with {len(records)} records')
            for name in tuple(pending):
                if len(active) >= 2*WORKERS:
                    break
                if Path(name).is_file():
                    active.add(pool.submit(prepare, pending.pop(name)))
            for task in tuple(active):
                if task.done():
                    records.append(task.result())
                    active.remove(task)
                    if len(records) % 24 == 0:
                        print(f'Validated and registered {len(records)}/{len(entries)} detector inputs', flush=True)
            if pending or active:
                time.sleep(2)
    assert len(records) == len(entries)
    records.sort(key=lambda r: r['path'])
    wcs_records = []
    for record in records:
        with asdf.open(record['aligned_wcs']) as model:
            wcs_records.append(dict(record, wcs=copy.deepcopy(model['wcs'])))
    wcs, shape, scale, reference_pixel_offset = mosaic_grid(wcs_records)
    for record, wr in zip(records, wcs_records, strict=True):
        record['bounds'] = footprint_bounds(wr, wcs, shape)
        record['prep_signature'] = hashlib.sha256(
            (record['signature'] + record['aligned_wcs'] + str(Path(record['aligned_wcs']).stat().st_mtime_ns)).encode()
        ).hexdigest()
    refined = sum(r['astrometry']['reference'] == 'Gaia DR3' for r in records)
    save('grid.json', dict(shape=list(shape), wcs_header=dict(wcs.to_header()), inputs=records,
                           pixel_scale_arcsec=scale, gaia_refined=refined,
                           reference_pixel_offset=reference_pixel_offset))
    print('Grid', shape, scale, 'Gaia fits accepted', refined, flush=True)


def tiles(index):
    info = json.loads(Path('grid.json').read_text())
    place = Path('tiles')
    place.mkdir(exist_ok=True)
    entries = [r for j, r in enumerate(info['inputs']) if j % TILE_JOBS == index]
    done = []
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=FORK) as pool:
        for future in as_completed([pool.submit(resample_tile, rec, info['wcs_header'], place, 128)
                                    for rec in entries]):
            done.append(future.result())
            if len(done) % 6 == 0:
                print(f'Resampled {len(done)}/{len(entries)}', flush=True)
    save(place / f'batch_{index:02}.json', done)


def fit():
    grid_info = json.loads(Path('grid.json').read_text())
    info = {r['path']: r for r in grid_info['inputs']}
    tileset = []
    for index in range(TILE_JOBS):
        tileset.extend(json.loads(Path(f'tiles/batch_{index:02}.json').read_text()))
    tileset.sort(key=lambda t: t['input'])
    assert len(tileset) == len(info) and set(info) == {t['input'] for t in tileset}
    wcs = WCS(grid_info['wcs_header'])
    errors = []
    for tile in tileset:
        mapping, error = map_detector(info[tile['input']], tile['bounds'], wcs)
        tile['spline_mapping'] = mapping
        errors.append(error)
    print('Measuring matched-cell median differences across Orion', flush=True)
    observations = measure_overlaps(tileset, wcs, tuple(grid_info['shape']), CENTER,
                                   locate=True, mask_objects=False, scene_level=True, workers=WORKERS)
    # Shrink the relative fit toward the original calibrated baseline, even
    # when the full correction looks useful in the overlaps.
    damping = .75
    nodes, stats = fit_splines(observations[:, :8], tileset, correction_scale=damping,
                              scene_levels=observations[:, 8])
    stats.update(applied_scale=damping if stats['applied'] else 0., object_masking=False,
                 sky_zero_point='original calibrated images', max_mapping_error_pixels=max(errors))
    for t, strengths in zip(tileset, nodes, strict=True):
        t['spline_nodes_mjysr'] = strengths.tolist()
    save('sky_spline.json', dict(statistics=stats, node_shape=[NY, NX], knots_x=X_KNOTS.tolist(),
                                knots_y=Y_KNOTS.tolist(), tiles=tileset))
    print('ORION SKY SPLINE', json.dumps(stats), flush=True)


def partition(index, height):
    return index * height // SLABS, (index+1) * height // SLABS


def reduce(index):
    grid_info = json.loads(Path('grid.json').read_text())
    fit = json.loads(Path('sky_spline.json').read_text())
    shape = tuple(grid_info['shape'])
    first, end = partition(index, shape[0])
    place = Path('slabs') / f'{index:02}'
    place.mkdir(parents=True, exist_ok=True)
    tileset = [t for t in fit['tiles'] if t['bounds'][1] < end and t['bounds'][3] > first]
    _, hist, rejected = reduce_tiles(tileset, WCS(grid_info['wcs_header']), shape, place,
                                     128, 'clipped_mean', WORKERS, raw_rows=(first,end))
    assert sum(hist) == (end-first)*shape[1]
    save(place/'complete.json', dict(rows=[first,end], history=hist, rejected_samples=rejected))
    print('SLAB VERIFIED', first, end, flush=True)


def merge_checksum(value, chunk):
    assert len(chunk) % 4 == 0
    value += int(np.frombuffer(chunk, dtype='>u4').sum(dtype=np.uint64))
    while value >> 32:
        value = (value & 0xffffffff) + (value >> 32)
    return value


def header_for(grid_info, sky_stats, index, name, dtype, unit):
    height, width = grid_info['shape']
    header = fits.Header()
    if index == 0:
        header['SIMPLE'] = True
    else:
        header['XTENSION'] = 'IMAGE'
    header['BITPIX'] = (int(dtype[-1]) * 8) * (-1 if 'f' in dtype else 1)
    header['NAXIS'] = 2
    header['NAXIS1'] = width
    header['NAXIS2'] = height
    if index == 0:
        header['EXTEND'] = True
    else:
        header['PCOUNT'] = 0
        header['GCOUNT'] = 1
    header['EXTNAME'] = name
    header.update(grid_info['wcs_header'])
    if unit is not None:
        header['BUNIT'] = unit
    header['FILTER'] = BAND
    header['PROGRAM'] = 1083
    header['DQMASK'] = DQ_BITS
    header['GOODWGT'] = .25
    header['NCOMBINE'] = len(grid_info['inputs'])
    header['NGAIA'] = grid_info['gaia_refined']
    if grid_info.get('astrometric_model'):
        header['ASTMODEL'] = (grid_info['astrometric_model'], 'Shared Gaia focal-plane solution')
        header['NMODEL'] = (grid_info['model_registered'], 'Inputs with modeled registration')
        if grid_info.get('sibling_registered'):
            header['NSIBWCS'] = (grid_info['sibling_registered'], 'Inputs using a same-exposure peer WCS')
    header['SPLNSKY'] = sky_stats['applied']
    header['SKYDAMP'] = sky_stats['applied_scale']
    header['SKYMETH'] = 'RELSPLIN'
    header['WEIGHT'] = 'EXPTIME'
    header['COMBINE'] = 'CLIPMEAN'
    header.add_history('Relative zero-mean splines from matched-sky medians; no absolute sky subtraction.')
    header.add_history('Damp the fitted relative correction toward zero; retain diffuse nebular emission.')
    header.add_history('ERR propagates independent input errors; excludes sky-fit uncertainty.')
    header['CHECKSUM'] = '0000000000000000'
    header['DATASUM'] = '0'
    return header


def write_at(fd, data, offset):
    chunk = memoryview(data)
    while len(chunk):
        count = os.pwrite(fd, chunk, offset)
        if count <= 0:
            raise OSError('FITS write did not advance')
        offset += count
        chunk = chunk[count:]


def write_plane(fd, section, slabs, reports, shape):
    prefix, name, dtype, header, offset, header_size, end = section
    cursor = offset + header_size
    checksum = 0
    carry = b''
    for slab, report in zip(slabs, reports, strict=True):
        path = slab / f'.mosaic_{prefix}.bin'
        top, bottom = report['rows']
        expected = (bottom-top)*shape[1]*np.dtype(dtype).itemsize
        if path.stat().st_size != expected:
            raise ValueError(f'Incorrect slab size: {path}')
        with path.open('rb') as data:
            while chunk := data.read(16*1024**2):
                write_at(fd, chunk, cursor)
                cursor += len(chunk)
                data_for_sum = carry + chunk
                aligned = len(data_for_sum) & ~3
                checksum = merge_checksum(checksum, memoryview(data_for_sum)[:aligned])
                carry = data_for_sum[aligned:]
    assert 0 <= end-cursor < 2880
    if carry:
        checksum = merge_checksum(checksum, carry.ljust(4,b'\0'))
    # Truncation reserved zero-filled space for the FITS data padding.
    header['DATASUM'] = str(checksum)
    helper = fits.PrimaryHDU()
    helper._header = header
    header['CHECKSUM'] = helper._calculate_checksum(checksum)
    updated = header.tostring().encode('ascii')
    assert len(updated) == header_size
    write_at(fd, updated, offset)
    print('Wrote',name,'through byte',end,flush=True)


def assemble():
    grid_info = json.loads(Path('grid.json').read_text())
    fit = json.loads(Path('sky_spline.json').read_text())
    shape = tuple(grid_info['shape'])
    slabs = [Path('slabs') / f'{index:02}' for index in range(SLABS)]
    reports = [json.loads((slab/'complete.json').read_text()) for slab in slabs]
    histogram = np.zeros(len(grid_info['inputs']) + 1, dtype=np.int64)
    for i, report in enumerate(reports):
        assert tuple(report['rows']) == partition(i,shape[0])
        hist = report['history']
        histogram[:len(hist)] += hist
    assert histogram.sum() == shape[0]*shape[1]
    final = Path(f'orion_{BAND.lower()}_stack.fits')
    partial = final.with_suffix('.fits.partial')
    # Each HDU occupies a known, disjoint byte range. Write two planes at a
    # time so a single slow Lustre stream does not hold up the full product.
    sections = []
    offset = 0
    for index, (prefix, name, dtype, unit) in enumerate(PLANES):
        header = header_for(grid_info, fit['statistics'], index, name, dtype, unit)
        header_size = len(header.tostring())
        size = shape[0] * shape[1] * np.dtype(dtype).itemsize
        end = offset + header_size + size + (-size % 2880)
        sections.append((prefix, name, dtype, header, offset, header_size, end))
        offset = end
    with partial.open('wb') as output:
        output.truncate(offset)
        with ThreadPoolExecutor(max_workers=2) as pool:
            tasks = [pool.submit(write_plane, output.fileno(), slab_info, slabs, reports, shape)
                     for slab_info in sections]
            for task in as_completed(tasks):
                task.result()
        os.fsync(output.fileno())
    wcs = WCS(grid_info['wcs_header'])
    x_c,y_c = map(lambda v: int(round(float(v))), wcs.world_to_pixel_values(*CENTER))
    with fits.open(partial, memmap=True) as hdus:
        assert [h.name for h in hdus] == [p[1] for p in PLANES]
        for hd in hdus:
            assert hd.shape == shape
            assert all(hd.header[k] == v for k,v in grid_info['wcs_header'].items())
        count = hdus['NINPUT'].data
        rng = np.random.default_rng(1083)
        yy,xx = rng.integers(shape[0],size=4096),rng.integers(shape[1],size=4096)
        assert np.array_equal(np.isfinite(hdus['SCI'].data[yy,xx]),count[yy,xx]>0)
        assert np.array_equal(hdus['EXPTIME'].data[yy,xx]>0,count[yy,xx]>0)
        center_depth = dict(ninput=int(count[y_c,x_c]), exptime_s=float(hdus['EXPTIME'].data[y_c,x_c]))
        # Verify the data used by the exposure-weighted mean at independent pixels.
        good = (count[yy,xx]>0) & (hdus['NREJECT'].data[yy,xx]==0)
        y,x=yy[good][:128],xx[good][:128]
        assert len(x)==128
        science=np.zeros(len(x))
        seconds=np.zeros(len(x))
        samples=np.zeros(len(x),int)
        for tile in fit['tiles']:
            x0,y0,x1,y1=tile['bounds']
            found=np.flatnonzero((x>=x0)&(x<x1)&(y>=y0)&(y<y1))
            if not len(found):
                continue
            with fits.open(tile['output'],memmap=True) as source:
                values=source[0].data[y[found]-y0,x[found]-x0]
            finite=np.isfinite(values)
            found=found[finite]
            values=values[finite]
            if any(tile['spline_nodes_mjysr']):
                values=values-sky_surface(tile).ev(y[found],x[found])
            duration=tile['exposure_time']
            science[found]+=values*duration
            seconds[found]+=duration
            samples[found]+=1
        np.testing.assert_allclose(hdus['SCI'].data[y,x],science/seconds,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(hdus['EXPTIME'].data[y,x],seconds,rtol=1e-12)
        np.testing.assert_array_equal(count[y,x],samples)
    partial.replace(final)
    save('stack_report.json', dict(product=str(final.resolve()), shape=list(shape), bytes=final.stat().st_size,
                                   valid_pixels=int(histogram[1:].sum()), exposure_count_histogram=histogram.tolist(),
                                   center=center_depth, gaia_refined=grid_info['gaia_refined'],
                                   astrometric_model=grid_info.get('astrometric_model'),
                                   model_registered=grid_info.get('model_registered'),
                                   sibling_registered=grid_info.get('sibling_registered', 0),
                                   astrometry_model_sha256=grid_info.get('astrometry_model_sha256'),
                                   inputs=len(grid_info['inputs']), rejected_samples=sum(r['rejected_samples'] for r in reports),
                                   pixel_scale_arcsec=SCALE, reference_pixel_offset=grid_info['reference_pixel_offset'],
                                   sky_spline=fit['statistics']))
    print('ORION STACK VERIFIED', center_depth, final.stat().st_size, flush=True)


if __name__ == '__main__':
    method = dict(gaia=gaia, grid=grid, tiles=tiles, fit=fit, reduce=reduce, assemble=assemble)[sys.argv[1]]
    method(*(map(int,sys.argv[2:])))
