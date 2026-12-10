"""Fit a small per-image additive vertical gradient from common off-galaxy sky."""
from pathlib import Path

import numpy as np

WARM_RETAINED_MASK = 1 | (1 << 10) | (1 << 11)
SPACING = 48
EDGE_CAP = .0025  # MJy/sr, at either native detector edge.


def sample(record, header, shape, center):
    import asdf
    from astropy.wcs import WCS
    from stack_six_bands import masked_bilinear

    x0, y0, x1, y1 = record['bounds']
    sy0 = (y0 + SPACING - 1) // SPACING
    sx0 = (x0 + SPACING - 1) // SPACING
    iy, ix = np.mgrid[sy0:(y1 + SPACING - 1)//SPACING,
                      sx0:(x1 + SPACING - 1)//SPACING]
    grid_width = (shape[1] + SPACING - 1) // SPACING
    nodes = iy * grid_width + ix
    ra, dec = WCS(header).all_pix2world(ix * SPACING, iy * SPACING, 0)
    d, d0 = np.radians(dec), np.radians(center[1])
    cos_sep = np.sin(d) * np.sin(d0) + np.cos(d) * np.cos(d0) * np.cos(np.radians(ra - center[0]))
    outside = cos_sep < np.cos(np.radians(.22))
    with asdf.open(record['aligned_wcs']) as af:
        x, y = af['wcs'].invert(ra[outside], dec[outside], with_bounding_box=False)
    with asdf.open(record['path']) as af:
        image = af['roman']
        data = np.asarray(image['data'], np.float32) * record['scale']
        data -= record['sky_mjysr']
        err = np.asarray(image['err'], np.float32) * record['scale']
        keep = ((np.asarray(image['dq']) & WARM_RETAINED_MASK) == 0) & np.isfinite(data)
        keep &= np.isfinite(err) & (err > 0)
        value, variance, _ = masked_bilinear(data, np.square(err), keep, x, y)
    valid = np.isfinite(value) & np.isfinite(variance) & (variance > 0)
    level = np.median(value[valid]) if valid.any() else 0.
    sigma = 1.4826 * np.median(np.abs(value[valid] - level)) if valid.any() else 0.
    if valid.any():
        valid &= np.abs(value-level) < 5 * np.maximum(sigma, np.sqrt(variance))
    y_norm = 2*y[valid] / (record['shape'][0] - 1) - 1
    return nodes[outside][valid], y_norm, value[valid], variance[valid]


def vertical_fit(samples, count):
    """Remove common sky from the residual, and fit centered detector-y ramps."""
    from scipy.sparse.linalg import LinearOperator, cg

    nodes, vertical, data, variance = (np.concatenate(cols) for cols in zip(*samples, strict=True))
    index = np.repeat(np.arange(count), [len(s[0]) for s in samples])
    if not len(nodes):
        return np.zeros(count), {'applied': False, 'reason': 'No uncontaminated overlap samples'}
    _, node = np.unique(nodes, return_inverse=True)
    keep = np.bincount(node)[node] >= 2
    index, node, vertical, data, variance = (x[keep] for x in (index, node, vertical, data, variance))
    if not len(node):
        return np.zeros(count), {'applied': False, 'reason': 'No shared sky samples'}
    n_sky = int(node.max()) + 1
    base = 1 / np.maximum(variance, .25 * np.median(variance))
    held = ((nodes[keep] % 7) == 1)  # All measurements of a sky point stay together.

    def remove_sky(v, w, n, totals):
        averages = np.bincount(n, weights=w*v, minlength=n_sky)
        np.divide(averages, totals, out=averages, where=totals > 0)
        return v - averages[n]

    def solve(selected):
        i, n, y, d, w0 = (x[selected] for x in (index, node, vertical, data, base))
        support = np.bincount(i, weights=y*y, minlength=count) >= 60
        y = np.where(support[i], y, 0)
        w = w0.copy()
        p = np.zeros(count)
        for _ in range(4):
            totals = np.bincount(n, weights=w, minlength=n_sky)
            diag = np.bincount(i, weights=w*y*y, minlength=count)
            if not np.any(diag > 0):
                return p
            ridge = .03 * np.median(diag[diag > 0])
            def transpose(v):
                return np.bincount(i, weights=y*v, minlength=count)
            def normal(coef):
                return transpose(w*remove_sky(y*coef[i], w, n, totals)) + ridge*coef
            matrix = LinearOperator((count,count), matvec=normal, dtype=float)
            precond = LinearOperator((count,count), matvec=lambda v: v/(diag+ridge), dtype=float)
            p, info = cg(matrix, transpose(w*remove_sky(d,w,n,totals)), x0=p, M=precond, rtol=1e-7)
            if info != 0 or not np.isfinite(p).all():
                raise RuntimeError('Vertical background fit did not converge')
            p = np.clip(p, -EDGE_CAP, EDGE_CAP)
            resid = remove_sky(d-y*p[i], w, n, totals)
            sigma = 1.4826*np.median(np.abs(resid-np.median(resid)))
            w = w0 * np.minimum(1., 2.5*max(sigma,1e-8)/np.maximum(abs(resid),1e-12))
        return p

    trial = solve(~held)
    i, n, y, d, w = (x[held] for x in (index, node, vertical, data, base))
    totals = np.bincount(n, weights=w, minlength=n_sky)
    before = remove_sky(d,w,n,totals)
    after = remove_sky(d-y*trial[i],w,n,totals)
    edge = abs(y) > .70
    if edge.sum() < 300:
        return np.zeros(count), {'applied': False, 'reason': 'Too few withheld edge samples'}
    # Compare systematic detector-edge offsets, using one median per supported
    # image/edge rather than letting individual noisy pixels drive acceptance.
    edge_bins = 2*i + (y > 0)
    paired = [(float(np.median(before[k])),float(np.median(after[k])))
              for j in np.unique(edge_bins[edge])
              if (k := edge & (edge_bins == j)).sum() >= 20]
    if not paired:
        return np.zeros(count), {'applied': False, 'reason': 'No validated edge offsets'}
    b, a = np.asarray(paired).T
    old = float(np.sqrt(np.mean(b*b)))
    new = float(np.sqrt(np.mean(a*a)))
    rms_before = float(np.sqrt(np.average(before**2,weights=w)))
    rms_after = float(np.sqrt(np.average(after**2,weights=w)))
    accepted = new < .98*old and rms_after <= 1.005*rms_before
    final = solve(np.ones(len(data), bool)) if accepted else np.zeros(count)
    return final, dict(applied=bool(accepted), withheld_edge_bins=len(paired), heldout_samples=int(held.sum()),
                       edge_before_mjysr=old, edge_after_mjysr=new, rms_before_mjysr=rms_before,
                       rms_after_mjysr=rms_after, max_applied_edge_mjysr=float(np.max(abs(final))),
                       cap_mjysr=EDGE_CAP, fitting_spacing_pixels=SPACING,
                       model='Zero-centered native detector y ramp; no detector-x term')
