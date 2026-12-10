"""Fit zero-mean SCA exposure offsets from source-masked common-sky overlaps."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

import numpy as np
from astropy.io import fits
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


BLOCK = 512
STRIDE = 16
MIN_SAMPLES = 24


def source_free(values, valid):
    sky = values[valid]
    median = np.median(sky)
    scatter = max(1.4826 * np.median(np.abs(sky - median)), 1e-8)
    return valid & (values < median + 3 * scatter) & (values > median - 5 * scatter)


def sample_tile(indexed_tile):
    i, tile = indexed_tile
    cells = []
    x0, y0, x1, y1 = tile['bounds']
    with fits.open(tile['output'], memmap=True) as hdus:
        data = hdus[0].data
        sample_x, sample_y = (-x0) % STRIDE, (-y0) % STRIDE
        sampled_tile = np.array(data[sample_y::STRIDE, sample_x::STRIDE], dtype=np.float32)
        for by in range(y0 // BLOCK, (y1 - 1) // BLOCK + 1):
            for bx in range(x0 // BLOCK, (x1 - 1) // BLOCK + 1):
                left, top = bx * BLOCK, by * BLOCK
                start_x = max(left, (x0 + STRIDE - 1) // STRIDE * STRIDE)
                start_y = max(top, (y0 + STRIDE - 1) // STRIDE * STRIDE)
                stop_x, stop_y = min(left + BLOCK, x1), min(top + BLOCK, y1)
                row0, col0 = (start_y-y0-sample_y)//STRIDE, (start_x-x0-sample_x)//STRIDE
                rows, cols = len(range(start_y, stop_y, STRIDE)), len(range(start_x, stop_x, STRIDE))
                cutout = sampled_tile[row0:row0+rows, col0:col0+cols]
                if np.count_nonzero(np.isfinite(cutout)) < MIN_SAMPLES:
                    continue
                sampled = np.full((BLOCK // STRIDE, BLOCK // STRIDE), np.nan, np.float32)
                row, col = (start_y - top) // STRIDE, (start_x - left) // STRIDE
                sampled[row:row + cutout.shape[0], col:col + cutout.shape[1]] = cutout
                cells.append(((by, bx), (i, sampled)))
    return cells


def measure_overlaps(tiles, wcs, shape, center, *, locate=False, mask_objects=True, scene_level=False, workers=1):
    """Return one robust matched-sky median difference per pair and 512px cell."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    reference = SkyCoord(*center, unit='deg')
    cells = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, patch in enumerate(pool.map(sample_tile, enumerate(tiles)), 1):
            for key, value in patch:
                cells.setdefault(key, []).append(value)
            if number % 108 == 0:
                print(f'Sampled overlaps from {number}/{len(tiles)} images', flush=True)

    pairs = []
    for (by, bx), views in sorted(cells.items()):
        if len(views) < 2:
            continue
        y, x = np.mgrid[by*BLOCK:(by+1)*BLOCK:STRIDE, bx*BLOCK:(bx+1)*BLOCK:STRIDE]
        usable_sky = (y < shape[0]) & (x < shape[1])
        if mask_objects:
            ra, dec = wcs.all_pix2world(x, y, 0)
            usable_sky &= reference.separation(SkyCoord(ra, dec, unit='deg')) > 0.22*u.deg
        good_views = []
        for i, data in views:
            valid = usable_sky & np.isfinite(data)
            if np.count_nonzero(valid) >= MIN_SAMPLES:
                good_views.append((i, data, source_free(data, valid) if mask_objects else valid))
        for (i, first, a), (j, second, b) in combinations(good_views, 2):
            good = a & b
            n = np.count_nonzero(good)
            if n >= MIN_SAMPLES:
                pair = (i, j, float(np.median(first[good] - second[good])), n, by, bx)
                if locate:
                    pair += (float(np.median(x[good])), float(np.median(y[good])))
                if scene_level:
                    pair += (float(np.median((first[good] + second[good]) / 2)),)
                pairs.append(pair)
    return np.array(pairs, dtype=float)


def fit_offsets(pairs, count):
    if pairs.ndim != 2 or len(pairs) < 20:
        raise ValueError('Too few source-masked SCA overlaps')
    i, j = pairs[:, :2].astype(int).T
    difference, support = pairs[:, 2:4].T
    held = (pairs[:, 4].astype(int)*19 + pairs[:, 5].astype(int)*31) % 5 == 0
    base = np.sqrt(support / np.median(support))

    def solve(selected):
        left, right = i[selected], j[selected]
        graph = csr_matrix((np.ones(len(left)), (left, right)), shape=(count, count))
        components, label = connected_components(graph, directed=False)
        weight0, values = base[selected], difference[selected]
        weight = weight0.copy()
        for _ in range(8):
            normal = np.diag(np.bincount(left, weight, count) + np.bincount(right, weight, count))
            np.add.at(normal, (left, right), -weight)
            np.add.at(normal, (right, left), -weight)
            rhs = np.bincount(left, weight * values, count) - np.bincount(right, weight * values, count)
            # One exact zero-mean constraint per independently connected component.
            gauge = (np.arange(components)[:, None] == label).astype(float)
            offsets = np.linalg.solve(normal + gauge.T @ gauge, rhs)
            residual = values - (offsets[left] - offsets[right])
            scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 1e-8)
            weight = weight0 * np.minimum(1, 1.5*scale / np.maximum(np.abs(residual), 1e-12))
        offsets -= (np.bincount(label, offsets) / np.bincount(label))[label]
        return offsets, label, components

    trial, label, _ = solve(~held)
    test = held & (label[i] == label[j])
    if test.sum() < 20:
        raise ValueError('Too few independent overlap measurements for SCA offset validation')
    before = difference[test]
    after = before - (trial[i[test]] - trial[j[test]])
    limit = np.quantile(np.abs(before), 0.95)
    def rms(values):
        return float(np.sqrt(np.mean(np.minimum(np.abs(values), limit)**2)))
    old, new = rms(before), rms(after)
    applied = new < old
    offsets, labels, components = solve(np.ones(len(pairs), bool))
    if not applied:
        offsets[:] = 0
    return offsets, dict(applied=bool(applied), overlap_cells=int(len(pairs)), heldout_cells=int(test.sum()),
                         components=int(components), constrained_images=int(np.count_nonzero(np.bincount(labels)[labels] > 1)),
                         before_mjysr=old, after_mjysr=new, mean_mjysr=float(offsets.mean()),
                         rms_offset_mjysr=float(np.sqrt(np.mean(offsets**2))),
                         max_abs_offset_mjysr=float(np.max(np.abs(offsets))), block_pixels=BLOCK)
