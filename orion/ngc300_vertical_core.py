#!/usr/bin/env python3
"""Stack any number of F158 ASDF images on their own shared north-up TAN grid.

Uses the six-band stacker's DQ mask (7169), strictly masked bilinear sampling,
MJy/sr conversion, exposure-time weights, and independent error propagation.
Input footprints are resampled in parallel; a striped reducer bounds memory.
Completed tiles can be reused after Slurm requeue. Prepared Gaia-aligned GWCS
and smooth sky models can be supplied with --prepared-dir.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import warnings

import numpy as np
from stack_six_bands import common_grid, masked_bilinear, science_scale, finish_mean
from ngc300_vertical_match import WARM_RETAINED_MASK as DQ_BITS


def inspect_inputs(input_dir, manifest, prepared_dir=None):
    import asdf
    paths = sorted(input_dir.rglob('*_cal.asdf'))
    expected = {Path(p['file']).name for p in json.loads(manifest.read_text())}
    if len(paths) != len(expected) or {p.name for p in paths} != expected:
        raise ValueError(f'Inputs do not match manifest: found {len(paths)}, expected {len(expected)}')
    if not 1 <= len(paths) <= 65535:
        raise ValueError('NINPUT supports 1 to 65535 exposures')
    records = []
    for i, path in enumerate(paths):
        with asdf.open(path) as af:
            image = af.tree['roman']
            meta = image['meta']
            if str(meta['instrument']['optical_element']).upper() != 'F158':
                raise ValueError('Non-F158 image: ' + str(path))
            if image['data'].shape != image['err'].shape or image['data'].shape != image['dq'].shape:
                raise ValueError('Mismatched science/ERR/DQ shapes')
            duration = float(meta['exposure']['exposure_time'])
            if not np.isfinite(duration) or duration <= 0:
                raise ValueError('Invalid exposure_time: ' + str(path))
            records.append(dict(exposure_time=duration, path=str(path.resolve()), shape=tuple(image['data'].shape),
                                wcs=copy.deepcopy(meta['wcs']), scale=science_scale(image),
                                detector=str(meta['instrument']['detector'])))
        if prepared_dir is not None:
            summary = json.loads((prepared_dir / path.stem / 'summary.json').read_text())
            if summary['scale_to_mjysr'] != records[-1]['scale']:
                raise ValueError('Background/science units mismatch')
            with asdf.open(summary['aligned_wcs']) as aligned:
                records[-1]['wcs'] = copy.deepcopy(aligned['wcs'])
            records[-1].update(aligned_wcs=summary['aligned_wcs'], background=summary['background'],
                               prep_signature=summary['signature'],
                               astrometry=summary['astrometry'], sky=summary['sky'])
        print(f'Inspected {i+1}/{len(paths)}: {path.name}', flush=True)
    return records


def footprint_bounds(record, wcs, shape):
    h, w = record['shape']
    xs = np.linspace(-.5, w-.5, 257)
    ys = np.linspace(-.5, h-.5, 257)
    x = np.r_[xs, xs, np.full(257, -.5), np.full(257, w-.5)]
    y = np.r_[np.full(257, -.5), np.full(257, h-.5), ys, ys]
    ra, dec = record['wcs'](x, y, with_bounding_box=False)
    ox, oy = wcs.all_world2pix(ra, dec, 0)
    return (max(0, int(np.floor(ox.min()))-2),
            max(0, int(np.floor(oy.min()))-2),
            min(shape[1], int(np.ceil(ox.max()))+3),
            min(shape[0], int(np.ceil(oy.max()))+3))


def resample_tile(record, header, tile_dir, chunk_rows):
    import asdf
    from astropy.io import fits
    from astropy.wcs import WCS
    path = Path(record['path'])
    output = tile_dir / (path.stem + '.fits')
    sidecar = output.with_suffix('.json')
    stat = path.stat()
    min_good_weight = record.get('min_good_weight')
    signature = hashlib.sha256(json.dumps(dict(version=2, header=header,
        path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
        scale=record['scale'], bounds=record['bounds'],
        prep_signature=record.get('prep_signature'), min_good_weight=min_good_weight), sort_keys=True).encode()).hexdigest()
    if output.exists() and sidecar.exists():
        old = json.loads(sidecar.read_text())
        if old.get('signature') == signature:
            old['exposure_time'] = record['exposure_time']
            return old
    x0, y0, x1, y1 = record['bounds']
    tile_shape = (y1-y0, x1-x0)
    science = np.full(tile_shape, np.nan, np.float32)
    var_tile = np.full(tile_shape, np.nan, np.float32)
    target = WCS(header)
    with asdf.open(path) as af:
        image = af.tree['roman']
        data = np.array(getattr(image['data'], 'value', image['data']), dtype=np.float32)
        data *= record['scale']
        err = np.array(getattr(image['err'], 'value', image['err']), dtype=np.float32)
        err *= record['scale']
        variance = np.where(err >= 0, err.astype(np.float64)**2, np.nan)
        dq = np.asarray(image['dq'])
        good_pixels = ((dq & DQ_BITS) == 0) & np.isfinite(data)
        warm_eligible = int(np.count_nonzero(good_pixels & ((dq & 4096) != 0)))
        source_wcs = copy.deepcopy(image['meta']['wcs'])
    if 'aligned_wcs' in record:
        with asdf.open(record['aligned_wcs']) as aligned:
            source_wcs = copy.deepcopy(aligned['wcs'])
        if 'sky_mjysr' in record:
            data -= record['sky_mjysr']
            ramp = record.get('vertical_edge_mjysr', 0.)
            if ramp:
                data -= (ramp * np.linspace(-1., 1., data.shape[0], dtype=np.float32))[:, None]
        else:
            with fits.open(record['background'], memmap=True, checksum=True) as bg:
                if bg[0].data.shape != data.shape or bg[0].verify_checksum() != 1:
                    raise ValueError('Invalid background model')
                data -= bg[0].data
    if 'row_offsets' in record:
        with np.load(record['row_offsets']) as row_model:
            offsets = row_model['offset_mjysr']
            if offsets.shape != (data.shape[0],) or not np.isfinite(offsets).all():
                raise ValueError('Invalid native row-offset model')
            data -= offsets.astype(np.float32)[:, None]
    for start in range(y0, y1, chunk_rows):
        stop = min(start+chunk_rows, y1)
        y, x = np.mgrid[start:stop, x0:x1]
        ra, dec = target.all_pix2world(x, y, 0)
        sx, sy = source_wcs.invert(ra, dec, with_bounding_box=False)
        val, var, _ = masked_bilinear(data, variance, good_pixels, sx, sy,
                                     min_good_weight=min_good_weight)
        science[start-y0:stop-y0] = val
        var_tile[start-y0:stop-y0] = var
    tile_wcs = WCS(header)
    tile_wcs.wcs.crpix -= [x0, y0]
    tile_header = tile_wcs.to_header()
    tile_header['BUNIT'] = 'MJy/sr'
    tile_header['DQMASK'] = DQ_BITS
    if min_good_weight is not None:
        tile_header['GOODWGT'] = (min_good_weight, 'Good bilinear weight must exceed this fraction')
    if 'dark_update' in record:
        tile_header['DQMASK'] = 1025
        tile_header['DARKUPD'] = ('20261015', 'Residual dark correction and empirical mask')
    temp = output.with_suffix('.fits.tmp')
    fits.HDUList([fits.PrimaryHDU(science, tile_header),
                  fits.ImageHDU(var_tile, name='VAR')]).writeto(temp, overwrite=True, checksum=True)
    temp.replace(output)
    report = dict(exposure_time=record['exposure_time'], input=str(path), output=str(output.resolve()), bounds=list(record['bounds']),
                  shape=list(tile_shape), scale_to_mjysr=record['scale'], detector=record['detector'],
                  masked_input_pixels=int((~good_pixels).sum()), warm_eligible_native=warm_eligible,
                  usable_output_pixels=int(np.isfinite(science).sum()), signature=signature)
    if 'astrometry' in record:
        report.update(astrometry=record['astrometry'], prep_signature=record['prep_signature'])
    if 'sky' in record:
        report['sky'] = record['sky']
    if 'sky_mjysr' in record:
        report['sky_mjysr'] = record['sky_mjysr']
    if 'destriping' in record:
        report['destriping'] = record['destriping']
    if 'dark_update' in record:
        report['dark_update'] = record['dark_update']
    sidecar.write_text(json.dumps(report, indent=2)+'\n')
    return report


def add_samples(total, variance_total, count, error_count, values, variances):
    good = np.isfinite(values)
    valid_error = good & np.isfinite(variances) & (variances >= 0)
    total += np.where(good, values, 0)
    variance_total += np.where(valid_error, variances, 0)
    count += good
    error_count += valid_error


def clipped_mean(samples, variances, sigma=5., maxiters=5, min_samples=5, exposure_times=None):
    """Median/MAD clipping with a formal-noise floor; sparse pixels retain their mean."""
    keep = np.isfinite(samples)
    initial_count = keep.sum(axis=0)
    clip_pixels = initial_count >= min_samples
    if maxiters and clip_pixels.any():
        clip_values = samples[:, clip_pixels]
        clip_var = variances[:, clip_pixels]
        clip_keep = keep[:, clip_pixels]
        noise = np.sqrt(np.where(np.isfinite(clip_var) & (clip_var >= 0), clip_var, 0))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
            typical_noise = np.nanmedian(np.where(clip_keep & (noise > 0), noise, np.nan), axis=0)
            typical_noise = np.nan_to_num(typical_noise, nan=0)
            for _ in range(maxiters):
                active = np.where(clip_keep, clip_values, np.nan)
                center = np.nanmedian(active, axis=0)
                scatter = 1.4826*np.nanmedian(np.abs(active-center), axis=0)
                floor = np.maximum(typical_noise, 1e-7*(np.abs(center)+1))
                threshold = sigma*np.maximum(np.maximum(scatter, floor)[None], noise)
                reject = clip_keep & (clip_keep.sum(axis=0) >= min_samples)[None] & (np.abs(clip_values-center) > threshold)
                if not reject.any():
                    break
                clip_keep &= ~reject
        keep[:, clip_pixels] = clip_keep
    count = keep.sum(axis=0).astype(np.uint16)
    valid_error = keep & np.isfinite(variances) & (variances >= 0)
    durations = np.ones(len(samples)) if exposure_times is None else np.asarray(exposure_times, dtype=np.float64)
    if durations.shape != (len(samples),) or not np.all(np.isfinite(durations) & (durations > 0)):
        raise ValueError('Exposure durations must be finite positive seconds, one per input')
    weights = durations.reshape((-1,) + (1,)*(samples.ndim-1))
    exposure = np.where(keep, weights, 0).sum(axis=0, dtype=np.float64)
    total = (np.where(keep, samples, 0)*weights).sum(axis=0, dtype=np.float64)
    variance_total = (np.where(valid_error, variances, 0)*weights**2).sum(axis=0, dtype=np.float64)
    science = np.full(count.shape, np.nan, np.float32)
    error = np.full(count.shape, np.nan, np.float32)
    np.divide(total, exposure, out=science, where=exposure > 0)
    np.divide(np.sqrt(variance_total), exposure, out=error,
              where=(exposure > 0) & (valid_error.sum(axis=0) == count))
    result = (science, error, count, (initial_count-count).astype(np.uint16))
    return result if exposure_times is None else (*result, exposure)


def reduce_tiles(tiles, wcs, shape, output_dir, chunk_rows, combine='mean', workers=8, *, raw_rows=None):
    from astropy.io import fits
    output = output_dir / 'f158_stack.fits'
    working = [output_dir / ('.mosaic_' + name + '.bin') for name in ('science', 'err', 'count', 'reject', 'exposure')]
    first_row, end_row = (0, shape[0]) if raw_rows is None else raw_rows
    slab_shape = (end_row - first_row, shape[1])
    dtypes = ('>f4', '>f4', '>i2', '>i2', '>f8') if raw_rows is not None else ('f4', 'f4', 'i4', 'i4', 'f8')
    if raw_rows is not None and len(tiles) > np.iinfo(np.int16).max:
        raise ValueError('Raw count planes require fewer than 32768 tiles')
    # Signed FITS integers avoid BZERO scaling, preserving memory-mapped reads.
    science, err, ninput, nreject, exptime = [
        np.memmap(path, mode='w+', dtype=dtype, shape=slab_shape)
        for path, dtype in zip(working, dtypes, strict=True)
    ]
    coverage = np.zeros(len(tiles)+1, dtype=np.int64)
    rejected_total = 0
    # Read tile headers and create the memory maps once per band.
    # The OS pages in just the stripes actually being combined.
    tile_arrays = {}
    sky_surfaces = {}
    for tile in tiles:
        with fits.open(tile['output'], memmap=True) as hdus:
            tile_arrays[tile['output']] = (hdus[0].data, hdus['VAR'].data)
        if any(tile.get('spline_nodes_mjysr', ())):
            from ngc300_spline_background import sky_surface
            sky_surfaces[tile['output']] = sky_surface(tile)

    def combine_block(eligible, start, stop, left, right):
        block_shape = (stop-start, right-left)
        overlapping = [tile for tile in eligible
                       if tile['bounds'][2] > left and tile['bounds'][0] < right]
        if not overlapping:
            empty = np.full(block_shape, np.nan, np.float32)
            return empty, empty, np.zeros(block_shape, np.uint16), 0, 0
        samples = np.full((len(overlapping), *block_shape), np.nan, np.float32)
        variances = np.full_like(samples, np.nan)
        for index, tile in enumerate(overlapping):
            x0, y0, x1, y1 = tile['bounds']
            top, bottom = max(start, y0), min(stop, y1)
            lo, hi = max(left, x0), min(right, x1)
            dest = np.s_[top-start:bottom-start, lo-left:hi-left]
            src = np.s_[top-y0:bottom-y0, lo-x0:hi-x0]
            tile_sci, tile_var = tile_arrays[tile['output']]
            sky_offset = tile.get('relative_sky_mjysr', 0.)
            values = tile_sci[src]
            surface = sky_surfaces.get(tile['output'])
            if surface is not None:
                values = values - surface(np.arange(top, bottom), np.arange(lo, hi))
            samples[index][dest] = values - sky_offset if sky_offset else values
            variances[index][dest] = tile_var[src]
        active = np.isfinite(samples).any(axis=(1, 2))
        if not active.any():
            empty = np.full(block_shape, np.nan, np.float32)
            return empty, empty, np.zeros(block_shape, np.uint16), 0, 0
        return clipped_mean(samples[active], variances[active], maxiters=5 if combine == 'clipped_mean' else 0,
                            exposure_times=[t['exposure_time'] for t, present in zip(overlapping, active, strict=True) if present])

    # Select x and y intersecting tiles before allocating a sample cube.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(first_row, end_row, chunk_rows):
            stop = min(start+chunk_rows, end_row)
            eligible = [t for t in tiles if t['bounds'][3] > start and t['bounds'][1] < stop]
            columns = [(left, min(left+1024, shape[1])) for left in range(0, shape[1], 1024)]
            futures = [pool.submit(combine_block, eligible, start, stop, left, right)
                       for left, right in columns]
            for (left, right), future in zip(columns, futures):
                sc, er, co, re, et = future.result()
                dest = np.s_[start-first_row:stop-first_row, left:right]
                science[dest], err[dest], ninput[dest], nreject[dest], exptime[dest] = sc, er, co, re, et
                rejected_total += int(np.sum(re))
                coverage += np.bincount(co.ravel(), minlength=len(tiles)+1)
            if (start-first_row) % (16*chunk_rows) == 0 or stop == end_row:
                print(f'Reduced rows {start}:{stop} / {end_row}', flush=True)
    for array in (science, err, ninput, nreject, exptime):
        array.flush()
    if raw_rows is not None:
        return working, coverage.tolist(), rejected_total
    header = wcs.to_header()
    header['FILTER'] = 'F158'
    header['BUNIT'] = 'MJy/sr'
    header['DQMASK'] = (DQ_BITS, 'Rejected input DQ bits: 0,10,11')
    header['WEIGHT'] = ('EXPTIME', 'Weights are input meta.exposure.exposure_time')
    header['NCOMBINE'] = len(tiles)
    header['COMBINE'] = 'CLIPMEAN' if combine == 'clipped_mean' else 'MEAN'
    if combine == 'clipped_mean':
        header['CLIPSIG'] = 5.
        header['CLIPITER'] = 5
        header['CLIPMIN'] = 5
    header['RESAMPLE'] = 'BILINEAR'
    aligned = all('astrometry' in t for t in tiles)
    header['ASTREF'] = 'Gaia DR3' if aligned else 'Input GWCS'
    header['SKYSUB'] = all('sky' in t for t in tiles)
    if header['SKYSUB']:
        geometries = {tuple(np.atleast_1d(t['sky']['box_pixels']).tolist()) for t in tiles}
        filters = {tuple(t['sky']['mesh_filter']) for t in tiles}
        if len(geometries) != 1 or len(filters) != 1:
            raise ValueError('Mixed sky-model configurations')
        box = next(iter(geometries)); filt = next(iter(filters))
        header['SKYNY'] = int(box[0])
        header['SKYNX'] = int(box[-1])
        header['SKMFNY'] = int(filt[0])
        header['SKMFNX'] = int(filt[1])
        header['HISTORY'] = f'Background2D sky boxes (y,x)=({box[0]},{box[-1]}), mesh filter={filt}.'

    header['HISTORY'] = 'F158-only union grid; native WCS fitted to Gaia DR3.' if aligned else 'Supplied GWCS.'
    header['HISTORY'] = 'Strict mask before interpolation; exposure-time-weighted mean of retained samples.'
    header['HISTORY'] = 'ERR assumes independent input pixels; resampled output pixels are correlated.'
    header['HISTORY'] = 'ERR excludes sky-model uncertainty and clipping-selection uncertainty.'
    if any('dark_update' in t for t in tiles):
        if not all('dark_update' in t for t in tiles):
            raise ValueError('Mixed updated and original detector dark calibrations')
        header['DQMASK'] = (1025, 'Remaining DNU/DEAD; new detector rejections set DNU')
        header['DARKUPD'] = ('20261015', 'Residual dark correction and empirical mask')
        header['DKSIGMA'] = (.05, 'Dark rate shot-noise cutoff, electrons/s')
        header['DKUNC'] = (False, 'ERR excludes empirical median dark uncertainty')
        header['HISTORY'] = 'Subtract residual delta_D / applied flat before photometric scaling.'
        header['HISTORY'] = 'Reject g*(dark_slope+delta_D)/t > 0.0025; unstable/unknown map pixels excluded.'
        header['HISTORY'] = 'Inherited HOT/WARM replaced; ambiguous/unrelated DO_NOT_USE retained.'
    if all('destriping' in t for t in tiles):
        header['DESTRIPE'] = 'JOINTROW'
        header['DSROWST'] = 4
        header['DSSAMPLE'] = 4
        header['DSMINANG'] = 10.
        header['ROWUNC'] = (False, 'ERR excludes fitted row-model covariance/uncertainty')
        header['HISTORY'] = 'Paper-inspired joint sky/row fit on cross-roll overlaps: arXiv:2512.05949.'
        header['HISTORY'] = '4-pixel row knots; fixed source masks; Gaia GWCS; inverse-variance robust fitting.'
        header['HISTORY'] = 'Unsupported native row corrections are zero; calibrated SB units used throughout.'

    if combine == 'clipped_mean':
        header['HISTORY'] = 'Iterative 5-sigma median/MAD clipping with formal-error floor; minimum 5 samples.'
    for tile in tiles:
        header['HISTORY'] = 'Input: ' + Path(tile['input']).name
    coverage_header = wcs.to_header()
    coverage_header['FILTER'] = 'F158'
    coverage_header['BUNIT'] = 'count'
    exposure_header = wcs.to_header()
    exposure_header['BUNIT'] = 's'
    exposure_header['HISTORY'] = 'Sum of meta.exposure.exposure_time for samples retained after masking and clipping.'
    temp = output.with_suffix('.fits.tmp')
    fits.HDUList([fits.PrimaryHDU(science, header), fits.ImageHDU(err, header, name='ERR'),
                  fits.ImageHDU(ninput, coverage_header, name='NINPUT'),
                  fits.ImageHDU(nreject, coverage_header, name='NREJECT'),
                  fits.ImageHDU(exptime, exposure_header, name='EXPTIME')]).writeto(
                      temp, overwrite=True, checksum=True)
    temp.replace(output)
    with fits.open(output, checksum=True, memmap=True) as hdus:
        if any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in hdus):
            raise ValueError('FITS checksum failure')
        for hdu in hdus:
            if hdu.data.shape != shape or any(hdu.header[k] != v for k, v in wcs.to_header().items()):
                raise ValueError('Inconsistent common grid')
        for start in range(0, shape[0], chunk_rows):
            stop = min(start+chunk_rows, shape[0])
            count = hdus['NINPUT'].data[start:stop]
            if (count > len(tiles)).any() or not np.array_equal(
                    np.isfinite(hdus[0].data[start:stop]), count > 0):
                raise ValueError('Invalid science/coverage pixels')
            et = hdus['EXPTIME'].data[start:stop]
            lower = count * min(t['exposure_time'] for t in tiles)
            upper = count * max(t['exposure_time'] for t in tiles)
            if not np.all(np.isfinite(et)) or not np.array_equal(et > 0, count > 0) or (et < lower-1e-7).any() or (et > upper+1e-7).any():
                raise ValueError('Invalid retained exposure-time map')
    del science, err, ninput, nreject, exptime
    for path in working:
        path.unlink()
    return str(output.resolve()), {str(i): int(n) for i, n in enumerate(coverage) if n}, rejected_total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path('f158_download_manifest.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('stacks'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--chunk-rows', type=int, default=128)
    parser.add_argument('--pixel-scale', type=float)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--prepared-dir', type=Path)
    parser.add_argument('--combine', choices=('mean', 'clipped_mean'), default='mean')
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_rows < 1:
        parser.error('Worker and row counts must be positive')
    records = inspect_inputs(args.input_dir, args.manifest, args.prepared_dir)
    wcs, shape, scale = common_grid(records, args.pixel_scale, max_pixels=2_000_000_000)
    header = dict(wcs.to_header())
    for record in records:
        record['bounds'] = footprint_bounds(record, wcs, shape)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tile_dir = args.output_dir / 'tiles'
    tile_dir.mkdir(exist_ok=True)
    report = dict(shape=list(shape), pixel_scale_arcsec=scale, filter='F158', dq_mask=DQ_BITS,
                  ncombine=len(records), wcs_header=header, weighting='meta.exposure.exposure_time (seconds)',
                  method='Strict masked bilinear interpolation; ' + args.combine,
                  registration='Gaia DR3, proper motions to exposure epochs' if args.prepared_dir else 'Supplied GWCS; F158 data only',
                  sky_subtracted=args.prepared_dir is not None,
                  versions={p: importlib.metadata.version(p) for p in ('numpy', 'astropy', 'asdf', 'gwcs')},
                  inputs=[{k: v for k, v in r.items() if k != 'wcs'} for r in records])
    report_file = args.output_dir / 'stack_report.json'
    report_file.write_text(json.dumps(report, indent=2)+'\n')
    print(f'Common F158 grid: {shape}, {scale:.6f} arcsec/pixel; {len(records)} inputs', flush=True)
    if args.prepare_only:
        return
    tiles = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(resample_tile, {k: v for k, v in r.items() if k != 'wcs'},
                               header, tile_dir, args.chunk_rows) for r in records]
        for future in concurrent.futures.as_completed(futures):
            tile = future.result()
            if tile['usable_output_pixels'] == 0:
                raise ValueError('Input has no usable resampled pixels: ' + tile['input'])
            tiles.append(tile)
            print(f'Resampled {len(tiles)}/{len(records)}: {Path(tile["input"]).name}', flush=True)
    tiles.sort(key=lambda t: t['input'])
    report['tiles'] = tiles
    report_file.write_text(json.dumps(report, indent=2)+'\n')
    report['output'], report['coverage_pixels'], report['rejected_samples'] = reduce_tiles(
        tiles, wcs, shape, args.output_dir, args.chunk_rows, args.combine, args.workers)
    if args.combine == 'clipped_mean':
        report['clipping'] = dict(sigma=5, maxiters=5, min_samples=5,
                                  scale='median absolute deviation with formal-error floor')
    report['verification'] = 'All input footprints included; FITS checksums; shared SCI/ERR/NINPUT/NREJECT/EXPTIME grid; retained exposure bounds; finite science iff NINPUT > 0'
    report_file.write_text(json.dumps(report, indent=2)+'\n')
    print('Completed and verified F158 mosaic: ' + report['output'], flush=True)


if __name__ == '__main__':
    main()
