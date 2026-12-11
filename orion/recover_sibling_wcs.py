"""Recover one Orion detector WCS from same-exposure peers and reuse its other tiles."""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import asdf
from astropy.wcs import WCS
from gwcs.wcs import WCS as GWCS
import numpy as np

from apply_shared_wcs import basis, transform
from check_overlap_astrometry import compare, footprints_overlap
from ngc300_vertical_core import footprint_bounds, resample_tile


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def load_wcs(path):
    with asdf.open(path) as source:
        return deepcopy(source["wcs"])


def get_exposure(filename):
    return Path(filename).name.split("_wfi")[0]


def recover(target, siblings, mosaic):
    height, width = target["shape"]
    prior = load_wcs(target["aligned_wcs"])
    focal = next(step.frame for step in prior.pipeline if step.frame.name.lower() == "v2v3")
    distortion = prior.get_transform(prior.input_frame, focal)
    pixels = np.meshgrid(np.linspace(0, width-1, 9), np.linspace(0, height-1, 9))
    coordinates = distortion(*(grid.ravel() for grid in pixels))
    candidates = {}
    for record in siblings:
        peer = load_wcs(record["aligned_wcs"])
        attitude = peer.get_transform(focal.name, peer.output_frame)
        xy = np.column_stack(mosaic.all_world2pix(*attitude(*coordinates), 0))
        candidates[Path(record["path"]).name] = (peer.output_frame, attitude, xy)

    positions = np.stack([item[2] for item in candidates.values()])
    consensus = np.median(positions, axis=0)
    distance = np.linalg.norm(positions - consensus, axis=-1)
    chosen = int(np.argmin(np.sqrt(np.mean(distance**2, axis=-1))))
    source = list(candidates)[chosen]
    celestial, attitude, _ = candidates[source]
    representative = GWCS([(prior.input_frame, distortion), (focal, attitude), (celestial, None)])
    representative.bounding_box = ((-.5, width-.5), (-.5, height-.5))

    original_xy = np.column_stack([axis.ravel() for axis in pixels])
    ra, dec = mosaic.all_pix2world(*consensus.T, 0)
    desired = np.column_stack(representative.invert(ra, dec, with_bounding_box=False))
    origin = np.array([(width-1)/2, (height-1)/2])
    scale = origin.copy()

    def mapping(initial, mapped):
        fitted = np.linalg.lstsq(basis((initial-origin)/scale), mapped-initial, rcond=None)[0]
        fitted[0] += origin
        fitted[1, 0] += scale[0]
        fitted[2, 1] += scale[1]
        return fitted

    correction = transform(mapping(original_xy, desired), origin, scale)
    fit_pixels = np.column_stack(correction(*original_xy.T))
    correction.inverse = transform(mapping(fit_pixels, original_xy), origin, scale)
    corrected = GWCS([(prior.input_frame, correction | distortion), (focal, attitude), (celestial, None)])
    corrected.bounding_box = ((-.5, width-.5), (-.5, height-.5))
    yy, xx = np.meshgrid(np.linspace(.01, .99, 11)*(height-1), np.linspace(.01, .99, 11)*(width-1))
    check = np.column_stack((xx.ravel(), yy.ravel()))
    ra, dec = corrected(*check.T, with_bounding_box=False)
    inverse = np.column_stack(corrected.invert(ra, dec, with_bounding_box=False))
    roundtrip = float(np.linalg.norm(inverse-check, axis=1).max())
    sample_focal = distortion(*check.T)
    pred = np.array([np.column_stack(mosaic.all_world2pix(*peer(*sample_focal), 0))
                     for _, peer, _ in candidates.values()])
    pos = np.column_stack(mosaic.all_world2pix(ra, dec, 0))
    error = float(np.linalg.norm(pos-np.median(pred, axis=0), axis=1).max())
    if not np.isfinite(roundtrip) or roundtrip >= .01 or not np.isfinite(error) or error >= .1:
        raise ValueError(f"Recovered GWCS failed its geometry test: round trip {roundtrip:.5f}, consensus {error:.5f} pixels")
    return corrected, {"representative_sibling": source, "sibling_count": len(siblings),
                       "max_sibling_consensus_difference_pixels": error,
                       "inverse_error_pixels": roundtrip}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_band", type=Path, help="Original all-input shared-model directory")
    parser.add_argument("matches", type=Path, help="Saved Gaia matched-star records")
    parser.add_argument("per_image_residuals", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("band")
    parser.add_argument("target", help="Exact calibrated ASDF basename")
    args = parser.parse_args()

    source = args.source_band.resolve()
    output = args.output.resolve()
    if source == output:
        raise ValueError("The recovered output must use a separate directory")
    catalog = {row["name"]: row for path in args.matches.glob(f"matches_{args.band.lower()}_*.jsonl")
               for row in map(json.loads, path.read_text().splitlines())}
    with args.per_image_residuals.open() as stream:
        accepted = {row["file"]: row for row in csv.DictReader(stream)}
    original = read(source / "grid.json")
    records = {Path(r["path"]).name: r for r in original["inputs"]}
    target = records[args.target]
    if target["astrometry"]["independently_matched"] or len(records) != 432:
        raise ValueError("Expected an original, previously model-only target")
    eligible = [row for name,row in records.items() if name in catalog and name in accepted and
                float(accepted[name]["heldout_median_radial_pix"]) < .2]
    siblings = [row for row in eligible if get_exposure(row["path"]) == get_exposure(args.target)]
    if len(siblings) < 8:
        raise ValueError("Too few validated same-exposure SCA solutions")
    header = original["wcs_header"]
    mosaic = WCS(header)
    wcs, recovery = recover(target, siblings, mosaic)
    output.mkdir(parents=True, exist_ok=True)
    registered = output / Path(target["aligned_wcs"]).name
    temp = registered.with_suffix(".tmp")
    asdf.AsdfFile({"wcs": wcs}).write_to(temp)
    temp.replace(registered)
    target["aligned_wcs"] = str(registered)
    target["prep_signature"] = hashlib.sha256(registered.read_bytes()).hexdigest()
    target["bounds"] = list(footprint_bounds(dict(target, wcs=wcs), mosaic, original["shape"]))
    neighbors = [(row, catalog[Path(row["path"]).name]) for row in eligible
                 if footprints_overlap(row["bounds"],target["bounds"]) and
                 get_exposure(row["path"]) != get_exposure(args.target)]
    validation = compare(target, neighbors, mosaic)
    if not validation["agreement_confirmed"]:
        raise ValueError(f"Repaired WCS failed overlap validation: {validation}")
    recovery.update(validation)
    target["astrometry"] = dict(recovery, reference="Gaia DR3 same-exposure sibling WCS",
                                independently_matched=False, overlap_validated=True)
    print(json.dumps(target["astrometry"]), flush=True)

    destination = output / "tiles"
    destination.mkdir(exist_ok=True)
    replacement = resample_tile(target, header, destination, 128)
    count = 0
    for path in sorted((source/"tiles").glob("batch_*.json")):
        tiles = read(path)
        for i,tile in enumerate(tiles):
            if tile["input"] == target["path"]:
                tiles[i] = replacement
                count += 1
        save(destination/path.name, tiles)
    if count != 1 or len(list(destination.glob("batch_*.json"))) != 12:
        raise ValueError("Expected exactly one tile replacement across 12 batches")
    original.update(astrometric_model="SHRQSIB", sibling_registered=1)
    save(output/"grid.json", original)
    if (source/"overlap_astrometry.json").exists():
        checks = read(source/"overlap_astrometry.json")
        save(output/"overlap_astrometry.json",
             [validation if row["file"]==args.target else row for row in checks])
    save(output/"sibling_recovery.json", recovery)


if __name__ == "__main__":
    main()
