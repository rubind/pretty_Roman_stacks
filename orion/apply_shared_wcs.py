"""Build the fixed-grid Orion registration records from the shared Gaia model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import warnings

import asdf
from asdf.exceptions import AsdfConversionWarning, AsdfPackageVersionWarning
from astropy.modeling.models import Mapping, Polynomial2D, Scale, Shift
from astropy.wcs import WCS
import numpy as np

from ngc300_vertical_core import footprint_bounds

TERMS = ("c0_0", "c1_0", "c0_1", "c2_0", "c1_1", "c0_2")
warnings.filterwarnings("ignore", category=AsdfPackageVersionWarning)
warnings.filterwarnings("ignore", category=AsdfConversionWarning)


def basis(points):
    u, v = points.T
    return np.column_stack((np.ones(len(u)), u, v, u*u, u*v, v*v))


def transform(coefficients, origin, scale):
    normalize = (Shift(-origin[0]) | Scale(1/scale[0])) & (Shift(-origin[1]) | Scale(1/scale[1]))
    p, q = (Polynomial2D(2, **dict(zip(TERMS, column, strict=True))) for column in coefficients.T)
    return normalize | Mapping((0, 1, 0, 1)) | (p & q)


def axes_grid(width, height, fractions):
    xx, yy = np.meshgrid(fractions*(width-1), fractions*(height-1))
    return np.column_stack((xx.ravel(), yy.ravel()))


def register(task):
    rec, source_model, header, shape, model_digest = task
    path = Path(rec["path"])
    name = path.name
    expo = name.split("_wfi")[0]
    height, width = rec["shape"]
    model = source_model["models"]["fixed_sca"]
    origin = np.asarray(source_model["origin_v2v3_arcsec"])
    scale = np.asarray(source_model["scale_v2v3_arcsec"])
    coefficients = np.asarray(model["coefficients"]).copy()
    coefficients[0] += np.asarray(model["sca_offsets"][rec["detector"]]) + model["exposure_offsets"][expo]
    coefficients[0] += origin
    coefficients[1, 0] += scale[0]
    coefficients[2, 1] += scale[1]
    forward = transform(coefficients, origin, scale)
    with asdf.open(path, lazy_load=True) as product:
        wcs = product["roman"]["meta"]["wcs"]
        frame = next(frame for frame in wcs.available_frames if frame.lower() == "v2v3")
        to_telescope = wcs.get_transform(wcs.input_frame, frame)
        points = axes_grid(width, height, np.linspace(0, 1, 7))
        v23 = np.column_stack(to_telescope(*points.T))
        changed = np.column_stack(forward(*v23.T))
        # The near-identity quadratic has an accurate quadratic inverse over
        # this detector. Fit only the tiny inverse displacement for conditioning.
        inv = np.linalg.lstsq(basis((changed-origin)/scale), v23-changed, rcond=None)[0]
        inv[0] += origin
        inv[1, 0] += scale[0]
        inv[2, 1] += scale[1]
        forward.inverse = transform(inv, origin, scale)
        wcs.insert_transform(frame, forward, after=True)

        check = axes_grid(width, height, np.linspace(.015, .985, 12))
        sky = wcs(*check.T, with_bounding_box=False)
        back = np.column_stack(wcs.invert(*sky, with_bounding_box=False))
        error = float(np.linalg.norm(back-check, axis=1).max())
        if not np.isfinite(error) or error >= .01:
            raise ValueError(f"{name}: WCS round-trip error {error:.6f} pixels")
        max_shift = float(np.linalg.norm(changed-v23, axis=1).max()/.11)
        if not max_shift < 3:
            raise ValueError(f"{name}: correction exceeds 3 pixels")
        output = Path("registration") / f"{path.stem}.asdf"
        temp = output.with_suffix(".tmp")
        bounds = footprint_bounds(dict(rec, wcs=wcs), WCS(header), shape)
        asdf.AsdfFile({"wcs": wcs}).write_to(temp)
        with asdf.open(temp) as reopened:
            inverse = reopened["wcs"].invert(*sky, with_bounding_box=False)
            np.testing.assert_allclose(np.column_stack(inverse), back, atol=1.e-6, rtol=0)
        temp.replace(output)
    stat = path.stat()
    fingerprint = f"{model_digest}:{stat.st_size}:{stat.st_mtime_ns}"
    return dict(rec, aligned_wcs=str(output.resolve()), bounds=list(bounds),
                prep_signature=hashlib.sha256(fingerprint.encode()).hexdigest(),
                astrometry=dict(reference="Gaia DR3 shared quadratic with fixed SCA offsets",
                                independently_matched=name not in source_model["failed_detector_predictions"],
                                max_correction_pixels=max_shift, inverse_error_pixels=error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filter")
    parser.add_argument("previous_grid", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--workers", default=1, type=int)
    args = parser.parse_args()
    source_bytes = args.model.read_bytes()
    source_model = json.loads(source_bytes)[args.filter.upper()]
    original = json.loads(args.previous_grid.read_text())
    header, shape = original["wcs_header"], original["shape"]
    digest = hashlib.sha256(source_bytes + Path(__file__).read_bytes()).hexdigest()
    tasks = [(r, source_model, header, shape, digest) for r in original["inputs"]]
    Path("registration").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        registered = list(pool.map(register, tasks, chunksize=4))
    if len(registered) != 432 or any(r["filter"] != args.filter.upper() for r in registered):
        raise ValueError("Unexpected Orion band or number of registered images")
    result = dict(original, inputs=registered, gaia_refined=source_model["fixed_sca"]["detectors"],
                  model_registered=len(registered), astrometric_model="SHAREDQ",
                  astrometry_model_sha256=hashlib.sha256(source_bytes).hexdigest(),
                  reference_pixel_offset=[0, 0])
    temp = Path("grid.tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace("grid.json")
    print(f"{args.filter}: {len(registered)} registered on the original {shape} grid; "
          f"maximum round-trip error {max(r['astrometry']['inverse_error_pixels'] for r in registered):.6g} pixels",
          flush=True)


if __name__ == "__main__":
    main()
