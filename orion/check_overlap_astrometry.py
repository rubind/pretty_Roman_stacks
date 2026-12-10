"""Check model-only Orion detector images against Gaia stars seen in overlaps."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import warnings

import asdf
from asdf.exceptions import AsdfConversionWarning, AsdfPackageVersionWarning
from astropy.wcs import WCS
import numpy as np

from f158_gaia_match_helpers import DEFAULTS, associations, detect
from ngc300_vertical_core import DQ_BITS

SETTINGS = replace(DEFAULTS, fwhm=2.5, detection_sigma=4.5, max_stars=8000)
warnings.filterwarnings("ignore", category=AsdfPackageVersionWarning)
warnings.filterwarnings("ignore", category=AsdfConversionWarning)


def footprints_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def compare(target, neighbors, reference_wcs):
    stars_by_id = defaultdict(list)
    for neighbor, matches in neighbors:
        with asdf.open(neighbor["aligned_wcs"]) as model:
            solved = model["wcs"]
            sky = solved.get_transform("v2v3", solved.output_frame)(*np.asarray(matches["position"]).T)
        sky_pixels = np.column_stack(reference_wcs.all_world2pix(*sky, 0))
        for source_id, xy in zip(matches["gaia_ids"], sky_pixels, strict=True):
            if np.isfinite(xy).all():
                stars_by_id[source_id].append(xy)
    with asdf.open(target["path"]) as source:
        image = source["roman"]
        data = np.asarray(image["data"], dtype=np.float32) * target["scale"]
        bad = ((np.asarray(image["dq"]) & DQ_BITS) != 0) | ~np.isfinite(data)
        stars = detect(data, bad.astype(np.uint32), SETTINGS)
    observed = np.column_stack((stars["x"], stars["y"])) - 1
    summary = {"file": Path(target["path"]).name, "detections": len(observed),
               "overlapping_inputs": len(neighbors)}
    consensus = np.array([np.median(xy, axis=0) for xy in stars_by_id.values() if len(xy) >= 2])
    if not len(consensus):
        return dict(summary, reference_stars_in_tile=0, matches=0, agreement_confirmed=False)
    with asdf.open(target["aligned_wcs"]) as model:
        ra, dec = reference_wcs.all_pix2world(*consensus.T, 0)
        predicted = np.column_stack(model["wcs"].invert(ra, dec, with_bounding_box=False))
    height, width = target["shape"]
    predicted = predicted[np.isfinite(predicted).all(axis=1) & (predicted[:, 0] > 15) &
                          (predicted[:, 0] < width - 15) & (predicted[:, 1] > 15) &
                          (predicted[:, 1] < height - 15)]
    summary["reference_stars_in_tile"] = len(predicted)
    if not len(predicted) or not len(observed):
        return dict(summary, matches=0, agreement_confirmed=False)
    i, j, radial = associations(predicted, observed, 2.0)
    summary["matches"] = len(i)
    if len(i):
        differences = observed[j] - predicted[i]
        summary.update(median_offset_xy= np.median(differences, axis=0).tolist(),
                       median_residual_pixels=float(np.median(radial)),
                       p90_residual_pixels=float(np.percentile(radial, 90)))
    summary["agreement_confirmed"] = bool(
        len(i) >= 8 and summary["median_residual_pixels"] <= .5 and summary["p90_residual_pixels"] <= 1
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("matches_directory", type=Path)
    parser.add_argument("band")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    grid = json.loads(args.grid.read_text())
    wcs = WCS(grid["wcs_header"])
    catalog = {row["name"]: row for path in args.matches_directory.glob(f"matches_{args.band.lower()}_*.jsonl")
               for row in map(json.loads, path.read_text().splitlines())}
    accepted = [(rec, catalog[Path(rec["path"]).name]) for rec in grid["inputs"]
                if rec["astrometry"]["independently_matched"]]
    results = []
    for rec in grid["inputs"]:
        if rec["astrometry"]["independently_matched"]:
            continue
        neighbors = [(neighbor, matched) for neighbor, matched in accepted
                     if footprints_overlap(rec["bounds"], neighbor["bounds"])]
        try:
            result = compare(rec, neighbors, wcs)
        except (ValueError, RuntimeError) as error:
            result = {"file": Path(rec["path"]).name, "error": str(error), "agreement_confirmed": False}
        results.append(result)
        print(json.dumps(result), flush=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(results, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
