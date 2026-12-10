#!/usr/bin/env python3
"""Mean-stack Roman ASDF pairs onto one north-up TAN grid (MJy/sr).

Reject DO_NOT_USE, DEAD, HOT, WARM, and nonfinite science pixels before
bilinear interpolation. Any nonzero interpolation weight touching a bad
pixel rejects that exposure's sample; masked pixels never enter the mean.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

DQ_BITS = (1 << 0) | (1 << 10) | (1 << 11) | (1 << 12)  # 7169
FILTERS = ('F062', 'F087', 'F106', 'F129', 'F158', 'F184')


def science_scale(image):
    """Photom supplies the DN/s -> MJy/sr factor; Flux applies it."""
    import astropy.units as u
    unit = getattr(image['data'], 'unit', None)
    if unit is not None and unit.is_equivalent(u.MJy / u.sr):
        return float((1 * unit).to_value(u.MJy / u.sr))
    steps = image['meta']['cal_step']
    if unit is None and str(steps.get('flux', '')).upper() == 'COMPLETE':
        return 1.0
    rate_unit = unit is None or str(unit) in ('DN / s', 'dn / s')
    if rate_unit and str(steps.get('photom', '')).upper() == 'COMPLETE':
        scale = float(image['meta']['photometry']['conversion_megajanskys'])
        if np.isfinite(scale) and scale > 0:
            return scale
    raise ValueError('Cannot establish input surface-brightness units')


def inspect_inputs(input_dir):
    import asdf
    groups = {f: [] for f in FILTERS}
    records = []
    for path in sorted(input_dir.rglob('*_cal.asdf')):
        # Direct ASDF access also supports new Roman datamodel tags when the
        # installed roman_datamodels release predates those tags.
        with asdf.open(path) as af:
            image = af.tree['roman']
            band = str(image['meta']['instrument']['optical_element']).upper()
            if band not in groups:
                raise ValueError(f'Unexpected filter {band}: {path}')
            rec = dict(path=str(path.resolve()), filter=band,
                       shape=tuple(image['data'].shape),
                       wcs=copy.deepcopy(image['meta']['wcs']),
                       scale=science_scale(image))
        if len(rec['shape']) != 2:
            raise ValueError(f'Expected a 2-D image: {path}')
        groups[band].append(rec)
        records.append(rec)
    if any(len(v) != 2 for v in groups.values()):
        raise ValueError('Expected exactly two images per filter: ' +
                         str({f: len(v) for f, v in groups.items()}))
    return groups, records


def common_grid(records, pixel_scale=None, max_pixels=100_000_000):
    """Enclose sampled boundaries of all inputs on one undistorted grid."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    ref = records[0]
    ny, nx = ref['shape']
    ra, dec = ref['wcs']((nx - 1) / 2, (ny - 1) / 2)
    if pixel_scale is None:
        r, d = ref['wcs']([(nx - 1) / 2, (nx - 1) / 2 + 1],
                           [(ny - 1) / 2, (ny - 1) / 2])
        coords = SkyCoord(r, d, unit='deg')
        pixel_scale = float(coords[0].separation(coords[1]).arcsec)
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError('Pixel scale must be finite and positive')
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [float(ra), float(dec)]
    wcs.wcs.crpix = [1, 1]
    wcs.wcs.cdelt = [-pixel_scale / 3600, pixel_scale / 3600]
    wcs.wcs.radesys = 'ICRS'
    bounds = []
    for record in records:
        h, w = record['shape']
        xs = np.linspace(-0.5, w - 0.5, 257)
        ys = np.linspace(-0.5, h - 0.5, 257)
        x = np.r_[xs, xs, np.full(257, -0.5), np.full(257, w - 0.5)]
        y = np.r_[np.full(257, -0.5), np.full(257, h - 0.5), ys, ys]
        r, d = record['wcs'](x, y, with_bounding_box=False)
        ox, oy = wcs.all_world2pix(r, d, 0)
        if not (np.isfinite(ox).all() and np.isfinite(oy).all()):
            raise ValueError('Invalid input footprint')
        bounds.append((ox.min(), ox.max(), oy.min(), oy.max()))
    b = np.asarray(bounds)
    x0 = int(np.floor(b[:, 0].min())) - 2
    y0 = int(np.floor(b[:, 2].min())) - 2
    width = int(np.ceil(b[:, 1].max())) - x0 + 3
    height = int(np.ceil(b[:, 3].max())) - y0 + 3
    if width * height > max_pixels:
        raise ValueError(f'Unexpectedly large grid: {width} x {height}')
    wcs.wcs.crpix -= [x0, y0]
    return wcs, (height, width), pixel_scale


def masked_bilinear(data, variance, good_pixels, x, y, *, min_good_weight=None):
    """Resample science and variance, optionally renormalizing over good neighbors."""
    ny, nx = data.shape
    inside = (np.isfinite(x) & np.isfinite(y) & (x >= -1e-7) &
              (y >= -1e-7) & (x <= nx - 1 + 1e-7) & (y <= ny - 1 + 1e-7))
    xx = np.clip(np.where(inside, x, 0), 0, nx - 1)
    yy = np.clip(np.where(inside, y, 0), 0, ny - 1)
    ix, iy = np.floor(xx).astype(int), np.floor(yy).astype(int)
    dx, dy = xx - ix, yy - iy
    value = np.zeros(x.shape, dtype=np.float64)
    var = np.zeros(x.shape, dtype=np.float64)
    usable, error_ok = inside.copy(), inside.copy()
    if min_good_weight is not None:
        good_weight = np.zeros(x.shape, dtype=np.float64)
    for ox, oy, weight in ((0, 0, (1-dx)*(1-dy)), (1, 0, dx*(1-dy)),
                           (0, 1, (1-dx)*dy), (1, 1, dx*dy)):
        sx, sy = np.minimum(ix + ox, nx - 1), np.minimum(iy + oy, ny - 1)
        needed = weight > 0
        good = good_pixels[sy, sx]
        if min_good_weight is None:
            usable &= ~needed | good
        else:
            weight = np.where(good, weight, 0)
            good_weight += weight
            needed &= good
        v = variance[sy, sx]
        error_ok &= ~needed | (np.isfinite(v) & (v >= 0))
        value += weight * np.where(good, data[sy, sx], 0)
        var += weight**2 * np.where(np.isfinite(v) & (v >= 0), v, 0)
    if min_good_weight is not None:
        usable &= good_weight > min_good_weight
        np.divide(value, good_weight, out=value, where=usable)
        np.divide(var, good_weight**2, out=var, where=usable)
    value[~usable] = np.nan
    var[~(usable & error_ok)] = np.nan
    return value, var, usable


def finish_mean(total, variance_total, count, error_count):
    science = np.full(total.shape, np.nan, dtype=np.float32)
    error = np.full(total.shape, np.nan, dtype=np.float32)
    np.divide(total, count, out=science, where=count > 0)
    ok = (count > 0) & (error_count == count)
    np.divide(np.sqrt(variance_total), count, out=error, where=ok)
    return science, error


def stack_filter(band, records, wcs, shape, output_dir, chunk_rows):
    import asdf
    from astropy.io import fits
    total = np.zeros(shape, dtype=np.float64)
    variance_total = np.zeros(shape, dtype=np.float64)
    count = np.zeros(shape, dtype=np.uint8)
    error_count = np.zeros(shape, dtype=np.uint8)
    input_reports = []
    for record in records:
        with asdf.open(record['path']) as af:
            image = af.tree['roman']
            data = np.array(getattr(image['data'], 'value', image['data']), dtype=np.float32)
            data *= record['scale']
            err = np.array(getattr(image['err'], 'value', image['err']), dtype=np.float32)
            err *= record['scale']
            variance = np.where(err >= 0, err.astype(np.float64)**2, np.nan)
            good_pixels = ((np.asarray(image['dq']) & DQ_BITS) == 0) & np.isfinite(data)
        input_reports.append(dict(file=record['path'], scale_to_mjysr=record['scale'],
                                  masked_pixels=int((~good_pixels).sum())))
        print(f'{band}: resampling {Path(record["path"]).name}', flush=True)
        for start in range(0, shape[0], chunk_rows):
            stop = min(start + chunk_rows, shape[0])
            y, x = np.mgrid[start:stop, :shape[1]]
            ra, dec = wcs.all_pix2world(x, y, 0)
            sx, sy = record['wcs'].invert(ra, dec, with_bounding_box=False)
            value, var, good = masked_bilinear(data, variance, good_pixels, sx, sy)
            total[start:stop] += np.where(good, value, 0)
            variance_total[start:stop] += np.where(np.isfinite(var), var, 0)
            count[start:stop] += good
            error_count[start:stop] += good & np.isfinite(var)
        del data, err, variance, good_pixels
    science, error = finish_mean(total, variance_total, count, error_count)
    header = wcs.to_header()
    header['FILTER'] = band
    header['BUNIT'] = 'MJy/sr'
    header['DQMASK'] = (DQ_BITS, 'Rejected input DQ bits: 0,10,11,12')
    header['NCOMBINE'] = 2
    header['COMBINE'] = 'MEAN'
    header['RESAMPLE'] = 'BILINEAR'
    header['HISTORY'] = 'Strict mask before interpolation; equal-weight mean of valid exposures.'
    header['HISTORY'] = 'ERR propagates independent input variances; output pixels are correlated.'
    for record in records:
        header['HISTORY'] = 'Input: ' + Path(record['path']).name
    coverage_header = wcs.to_header()
    coverage_header['FILTER'] = band
    coverage_header['BUNIT'] = 'count'
    output = output_dir / f'{band.lower()}_stack.fits'
    temp = output.with_suffix('.fits.tmp')
    fits.HDUList([fits.PrimaryHDU(science, header),
                  fits.ImageHDU(error, header, name='ERR'),
                  fits.ImageHDU(count, coverage_header, name='NINPUT')]).writeto(
                      temp, overwrite=True, checksum=True)
    temp.replace(output)
    coverage = {str(n): int((count == n).sum()) for n in (0, 1, 2)}
    print(f'{band}: wrote {output}; coverage {coverage}', flush=True)
    return dict(filter=band, output=str(output), inputs=input_reports, coverage_pixels=coverage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('stacks'))
    parser.add_argument('--pixel-scale', type=float, help='arcsec/pixel; default: first input native scale')
    parser.add_argument('--chunk-rows', type=int, default=128)
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error('--chunk-rows must be positive')
    groups, records = inspect_inputs(args.input_dir)
    wcs, shape, scale = common_grid(records, args.pixel_scale)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'Common grid {shape}, {scale:.6f} arcsec/pixel; DQ mask {DQ_BITS}', flush=True)
    report = dict(shape=list(shape), pixel_scale_arcsec=scale, dq_mask=DQ_BITS,
                  method='Strict masked bilinear interpolation, equal-weight exposure mean',
                  wcs_header=dict(wcs.to_header()), filters=[])
    for band in FILTERS:
        report['filters'].append(stack_filter(band, groups[band], wcs, shape,
                                              args.output_dir, args.chunk_rows))
        (args.output_dir / 'stack_report.json').write_text(json.dumps(report, indent=2) + '\n')
    from astropy.io import fits
    for band in FILTERS:
        with fits.open(args.output_dir / f'{band.lower()}_stack.fits', checksum=True) as hdus:
            if any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in hdus):
                raise ValueError(f'{band}: FITS checksum failure')
            for hdu in hdus:
                if hdu.data.shape != shape or any(hdu.header[k] != v for k, v in wcs.to_header().items()):
                    raise ValueError(f'{band}: inconsistent common grid')
            n = hdus['NINPUT'].data
            if not np.isin(n, [0, 1, 2]).all() or not np.array_equal(np.isfinite(hdus[0].data), n > 0):
                raise ValueError(f'{band}: invalid coverage or science pixels')
    report['verification'] = 'Six identical grids; FITS checksums; finite science iff NINPUT > 0'
    (args.output_dir / 'stack_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Completed all six filters on the common grid', flush=True)


if __name__ == '__main__':
    main()
