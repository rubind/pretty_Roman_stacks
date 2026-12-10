"""Joint robust additive sky splines in normalized detector coordinates."""
import numpy as np
from numpy.polynomial.polynomial import polyval2d, polyvander2d
from scipy.interpolate import BSpline, RectBivariateSpline
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags, eye, kron, vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


X_KNOTS = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=float)
Y_KNOTS = np.array([0, 0, 0, 0, .5, 1, 1, 1, 1], dtype=float)
NX, NY = len(X_KNOTS) - 4, len(Y_KNOTS) - 4
NODES = NX * NY
NODE_PRIOR = .004
X_CURVATURE_PRIOR = .0015
Y_CURVATURE_PRIOR = .003


def native_xy(mapping, bounds, x, y):
    x0, y0, x1, y1 = bounds
    sx = 2 * (x-x0) / (x1-x0-1) - 1
    sy = 2 * (y-y0) / (y1-y0-1) - 1
    return tuple(polyval2d(sx, sy, matrix) for matrix in np.asarray(mapping))


def map_detector(record, bounds, wcs):
    """Derive and validate a smooth sky-grid to detector-coordinate transform."""
    import asdf

    height, width = record['shape']
    sample_y, sample_x = np.mgrid[0:1:13j, 0:1:13j]
    with asdf.open(record['aligned_wcs']) as af:
        ra, dec = af['wcs'](sample_x*(width-1), sample_y*(height-1), with_bounding_box=False)
    x, y = wcs.all_world2pix(ra, dec, 0)
    x0, y0, x1, y1 = bounds
    x_norm, y_norm = 2*(x-x0)/(x1-x0-1)-1, 2*(y-y0)/(y1-y0-1)-1
    design = polyvander2d(x_norm.ravel(), y_norm.ravel(), [3, 3])
    target = np.column_stack((sample_x.ravel(), sample_y.ravel()))
    hold = np.arange(len(design)) % 5 == 0
    mapping, *_ = np.linalg.lstsq(design[~hold], target[~hold], rcond=None)
    error = (design[hold] @ mapping - target[hold]) * [width-1, height-1]
    max_error = float(np.max(np.abs(error)))
    if not max_error < 4:
        raise ValueError(f'Detector-coordinate approximation exceeds 4 px: {max_error}')
    return mapping.T.reshape(2, 4, 4).tolist(), max_error


def spline_basis(x, y):
    bx = BSpline.design_matrix(np.clip(x, 0, 1), X_KNOTS, 3).toarray()
    by = BSpline.design_matrix(np.clip(y, 0, 1), Y_KNOTS, 3).toarray()
    return (by[:, :, None] * bx[:, None, :]).reshape(-1, NODES)


def sky_surface(tile):
    """Spline evaluation on a coarse grid for efficient, smooth FITS block reads."""
    x0, y0, x1, y1 = tile['bounds']
    x = np.linspace(x0, x1-1, max(4, (x1-x0)//32+1))
    y = np.linspace(y0, y1-1, max(4, (y1-y0)//32+1))
    xx, yy = np.meshgrid(x, y)
    native = native_xy(tile['spline_mapping'], tile['bounds'], xx.ravel(), yy.ravel())
    values = spline_basis(*native) @ tile['spline_nodes_mjysr']
    return RectBivariateSpline(y, x, values.reshape(len(y), len(x)))


def overlap_design(pairs, tiles):
    count = len(tiles)
    i, j = pairs[:, :2].astype(int).T
    x, y = pairs[:, 6:8].T
    nx = np.empty((2, len(pairs)))
    ny = np.empty_like(nx)
    for side, indices in enumerate((i, j)):
        for index, tile in enumerate(tiles):
            found = indices == index
            nx[side, found], ny[side, found] = native_xy(
                tile['spline_mapping'], tile['bounds'], x[found], y[found])
    basis = np.concatenate((spline_basis(nx[0], ny[0]), -spline_basis(nx[1], ny[1])), axis=1)
    columns = np.concatenate((i[:, None] * NODES + np.arange(NODES),
                              j[:, None] * NODES + np.arange(NODES)), axis=1)
    design = csr_matrix((basis.ravel(), columns.ravel(), np.arange(len(pairs)+1)*2*NODES),
                        shape=(len(pairs), count*NODES))
    design.eliminate_zeros()
    return design, np.any((ny < .18) | (ny > .82), axis=0)


def heldout_cells(pairs):
    by, bx = pairs[:, 4:6].astype(int).T
    return (by*19 + bx*31) % 5 == 0


def overlap_scores(before, after, selected):
    limit = np.quantile(np.abs(before[selected]), .95)
    return tuple(float(np.sqrt(np.mean(np.minimum(np.abs(a[selected]), limit)**2)))
                 for a in (before, after))


def fit_splines(pairs, tiles, *, comparison=None, correction_scale=1., scene_levels=None):
    if pairs.ndim != 2 or len(pairs) < 100:
        raise ValueError('Too few overlap measurements for a joint spline fit')
    count = len(tiles)
    i, j = pairs[:, :2].astype(int).T
    d, support = pairs[:, 2:4].T
    design, edge = overlap_design(pairs, tiles)
    base = np.sqrt(support / np.median(support))
    base *= np.where(edge, 1.5, 1.0)
    noise = max(1.4826*np.median(np.abs(d-np.median(d))), .001)
    dx = kron(eye(NY), np.diff(np.eye(NX), n=2, axis=0), format='csr')
    dy = kron(np.diff(np.eye(NY), n=2, axis=0), eye(NX), format='csr')
    prior = vstack((eye(NODES)*(noise/NODE_PRIOR),
                    dx*(noise/X_CURVATURE_PRIOR), dy*(noise/Y_CURVATURE_PRIOR)), format='csr')
    precision = kron(eye(count), prior.T @ prior, format='csr')

    def solve(selected):
        g = csr_matrix((np.ones(int(selected.sum())), (i[selected], j[selected])), shape=(count, count))
        components, labels = connected_components(g, directed=False)
        component_size = np.bincount(labels)
        gauge = coo_matrix((np.repeat(1/np.sqrt(component_size[labels]), NODES),
                            ((labels[:, None]*NODES + np.arange(NODES)).ravel(),
                             np.arange(count*NODES))), shape=(components*NODES, count*NODES)).tocsr()
        rows = design[selected]
        values = d[selected]
        w0 = base[selected]
        weight = w0.copy()
        for _ in range(6):
            weighted_transpose = rows.T @ diags(weight)
            normal = weighted_transpose @ rows + precision
            system = bmat([[normal, gauge.T], [gauge, None]], format='csc')
            rhs = np.r_[weighted_transpose @ values, np.zeros(gauge.shape[0])]
            nodes = spsolve(system, rhs)[:count*NODES]
            residual = values - rows @ nodes
            scatter = max(1.4826*np.median(np.abs(residual - np.median(residual))), 1e-8)
            weight = w0 * np.minimum(1., 1.5*scatter / np.maximum(np.abs(residual), 1e-12))
        nodes = nodes.reshape(count, NODES)
        if not np.isfinite(nodes).all() or np.max(np.abs(gauge @ nodes.ravel())) > 1e-10:
            raise ValueError('Sky spline failed the finite zero-mean constraint')
        nodes[component_size[labels] == 1] = 0.
        return nodes, labels, int(np.sum(component_size[labels] > 1))

    held = heldout_cells(pairs)
    trial, labels, _ = solve(~held)
    test = held & (labels[i] == labels[j])
    if (test & edge).sum() < 20:
        raise ValueError('Insufficient held-out detector-edge samples')
    corrected = d - correction_scale * (design @ trial.ravel())

    old, new = overlap_scores(d, corrected, test)
    edge_old, edge_new = overlap_scores(d, corrected, test & edge)
    applied = edge_new < edge_old and new <= 1.005 * old
    nodes, _, constrained = solve(np.ones(len(pairs), bool))
    if not applied:
        nodes[:] = 0
    nodes *= correction_scale
    stats = dict(applied=bool(applied), constrained_images=constrained, overlap_cells=len(pairs),
                 heldout_cells=int(test.sum()), heldout_edge_cells=int((test & edge).sum()),
                 before_mjysr=old, after_mjysr=new, edge_before_mjysr=edge_old, edge_after_mjysr=edge_new,
                 max_abs_node_mjysr=float(np.abs(nodes).max()),
                 max_abs_mean_node_mjysr=float(np.abs(nodes.mean(axis=0)).max()),
                 node_prior_mjysr=NODE_PRIOR,
                 curvature_prior_mjysr=[X_CURVATURE_PRIOR, Y_CURVATURE_PRIOR])
    if comparison is not None:
        common_design, before, masks = comparison
        after = before - correction_scale * (common_design @ trial.ravel())
        validation = {}
        for name, mask in masks.items():
            low, high = overlap_scores(before, after, mask)
            validation[name] = dict(samples=int(mask.sum()), before_mjysr=low, after_mjysr=high)
        stats['common_validation'] = validation
    if scene_levels is not None:
        upper_quartile = np.quantile(np.asarray(scene_levels)[test], .75)
        bright = test & (scene_levels >= upper_quartile)
        low, high = overlap_scores(d, corrected, bright)
        stats['bright_overlap'] = dict(samples=int(bright.sum()), before_mjysr=low, after_mjysr=high,
                                       scene_threshold_mjysr=float(upper_quartile))
    return nodes, stats
