"""Gaia refinement for accurate archive WCS, with held-out validation."""
import numpy as np

def fit_near_archive(data, bad, wcs, epoch, catalog, *, stars=None):
    import dataclasses
    import warnings
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    from astropy.time import Time
    import f158_gaia_match_helpers as helper
    settings = dataclasses.replace(helper.DEFAULTS, min_matches=8, min_fit_matches=8,
                                   fwhm=2.5, detection_sigma=4.5, max_stars=8000,
                                   translation_limit=2500, max_median_residual=.5)
    if stars is None:
        stars = helper.detect(data, bad.astype(np.uint32), settings)
    if len(stars) < settings.min_matches:
        raise ValueError(f'Only {len(stars)} clean image detections')
    coords = SkyCoord(ra=np.asarray(catalog['ra'])*u.deg, dec=np.asarray(catalog['dec'])*u.deg,
                      pm_ra_cosdec=np.asarray(catalog['pmra'])*u.mas/u.yr,
                      pm_dec=np.asarray(catalog['pmdec'])*u.mas/u.yr,
                      obstime=Time(np.asarray(catalog['ref_epoch']), format='jyear'))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='.*distance overridden.*')
        propagated = coords.apply_space_motion(new_obstime=Time(epoch))
    gx, gy = wcs.invert(propagated.ra.deg, propagated.dec.deg, with_bounding_box=False)
    pred = np.column_stack((gx, gy))+1
    size = np.asarray(data.shape[::-1])
    inside = np.isfinite(pred).all(1) & np.all((pred > -2200) & (pred < size+2200), axis=1)
    indices = np.flatnonzero(inside)
    indices = indices[np.argsort(np.ma.asarray(catalog['phot_g_mean_mag'], dtype=float).filled(np.inf)[indices])]
    pred = pred[indices]
    observed = np.column_stack((stars['x'], stars['y']))
    center = (size+1)/2
    # The archive solution is already close on this field. Match directly
    # near its predictions, then robustly fit and validate a small correction.
    ci, di, _ = helper.associations(pred, observed, 1.75)
    if len(ci) < 8:
        raise ValueError(f'Only {len(ci)} secure near-archive Gaia pairs')
    for _ in range(4):
        co = helper.fit_affine(pred[ci], observed[di], center, settings)
        dist = np.linalg.norm(observed[di] - helper.transform(pred[ci], co, center, settings), axis=1)
        ci, di = ci[dist < .75], di[dist < .75]
        if len(ci) < 8:
            raise ValueError(f'Only {len(ci)} near-archive Gaia inliers')
    co = helper.fit_affine(pred[ci], observed[di], center, settings)
    corners = np.array([[1,1],[1,size[1]],[size[0],1],size])
    corner_shift = float(np.max(np.linalg.norm(helper.transform(corners, co, center, settings) - corners, axis=1)))
    if corner_shift > 3:
        raise ValueError(f'Correction exceeds three pixels at a detector corner ({corner_shift:.3f})')
    scores = []
    test = np.arange(len(ci)) % 5 == 0
    held_co = helper.fit_affine(pred[ci][~test], observed[di][~test], center, settings)
    held_residual = observed[di][test]-helper.transform(pred[ci][test], held_co, center, settings)
    validation = np.linalg.norm(held_residual, axis=1)
    corrected = helper.aligned_gwcs(wcs, co, data.shape, settings)
    source_indices = indices[ci]
    ra, dec = propagated.ra.deg[source_indices], propagated.dec.deg[source_indices]
    ax, ay = corrected.invert(ra, dec, with_bounding_box=False)
    residual = observed[di]-np.column_stack((ax+1, ay+1))
    radial = np.linalg.norm(residual, axis=1)
    rms = float(np.sqrt(np.mean(radial**2)))
    quadrants = set(zip((observed[di, 0] > center[0]).astype(int),
                        (observed[di, 1] > center[1]).astype(int)))
    if (len(ci) < 8 or rms > .6 or np.median(validation) > .5 or
            np.percentile(validation, 90) > 1.0 or len(quadrants) < 2):
        raise ValueError(f'Gaia fit rejected: {len(ci)} matches, RMS {rms:.3f} pix, '
                         f'held-out median {np.median(validation):.3f}, quadrants {len(quadrants)}')
    matches = Table(dict(source_id=np.asarray(catalog['source_id'])[source_indices],
                         ra_epoch=ra, dec_epoch=dec, observed_x=observed[di, 0]-1,
                         observed_y=observed[di, 1]-1, residual_x=residual[:, 0],
                         residual_y=residual[:, 1], held_out=test))
    info = dict(reference='Gaia DR3', epoch=Time(epoch).utc.isot, pm_propagated=True,
                parallax_modeled=False, detections=len(stars), matches=len(ci),
                rms_pixels=rms, median_pixels=float(np.median(radial)),
                heldout_count=int(test.sum()), heldout_median_pixels=float(np.median(validation)),
                heldout_p90_pixels=float(np.percentile(validation, 90)),
                populated_quadrants=len(quadrants), affine_coefficients=co.tolist(),
                center_offset_pixels=co[2].tolist(), max_corner_shift_pixels=corner_shift,
                acceptance=dict(min_matches=8, min_quadrants=2, max_corner_shift_pixels=3, max_rms_pixels=.6,
                                max_heldout_median_pixels=.5, max_heldout_p90_pixels=1.0))
    return corrected, stars, matches, info
