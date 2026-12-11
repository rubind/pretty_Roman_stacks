"""Compare the four Orion FITS products with the fixed WCS and run reports."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

from astropy.io import fits
import numpy as np

BANDS = ("f062", "f106", "f158", "f213")
PLANES = {"SCI": -32, "ERR": -32, "NINPUT": 16, "NREJECT": 16, "EXPTIME": -64}
PACKAGES = ("numpy", "scipy", "astropy", "asdf", "gwcs", "photutils", "matplotlib",
            "asdf-astropy", "asdf-wcs-schemas", "asdf-transform-schemas", "roman-datamodels", "rad")


def versions():
    recorded = {"python": sys.version.split()[0]}
    for package in PACKAGES:
        try:
            recorded[package] = version(package)
        except PackageNotFoundError:
            continue
    return recorded


def verify(directory, band, reference, original):
    record = json.loads((directory / "stack_report.json").read_text())
    grid = json.loads((directory / "grid.json").read_text())
    product = directory / f"orion_{band}_stack.fits"
    assert product.stat().st_size == record["bytes"]
    ninputs = len(grid["inputs"])
    subset = directory / "subset.json"
    excluded = json.loads(subset.read_text())["excluded"] if subset.exists() else []
    model = grid["astrometric_model"]
    assert model in {"SHAREDQ", "SHRQSIB"}
    assert record["astrometric_model"] == model and record["model_registered"] == ninputs
    recovery_path = directory / "sibling_recovery.json"
    astrometry = [row["astrometry"] for row in grid["inputs"]]
    shared_astrometry = [row for row in astrometry if not row.get("overlap_validated")]
    if model == "SHRQSIB":
        recovery = json.loads(recovery_path.read_text())
        assert recovery["agreement_confirmed"] and grid["sibling_registered"] == 1
        assert record["sibling_registered"] == 1
        recovered, = (row for row in astrometry if row.get("overlap_validated"))
        assert all(recovered[key] == value for key, value in recovery.items())
    else:
        assert len(shared_astrometry) == ninputs
    assert ninputs == 432 - len(excluded)
    assert not set(excluded) & {Path(row["path"]).name for row in grid["inputs"]}
    assert grid["wcs_header"] == reference["wcs_header"] and grid["shape"] == reference["shape"]
    with fits.open(product, memmap=True) as hdus:
        assert [h.name for h in hdus] == list(PLANES)
        for h in hdus:
            assert h.header["BITPIX"] == PLANES[h.name]
            assert h.header["ASTMODEL"] == model and h.header["NMODEL"] == ninputs and h.header["NCOMBINE"] == ninputs
            if model == "SHRQSIB":
                assert h.header["NSIBWCS"] == 1
            assert h.header["FILTER"] == band.upper() and list(h.shape) == reference["shape"]
            assert all(h.header[k] == v for k, v in reference["wcs_header"].items())
            assert h.header["CHECKSUM"] != "0000000000000000" and "DATASUM" in h.header
        assert hdus["SCI"].header["BUNIT"] == "MJy/sr"
        assert hdus["EXPTIME"].header["BUNIT"] == "s"
        rng = np.random.default_rng(20261210)
        rows, cols = reference["shape"]
        # Assembly already checks independently scattered pixels. Sample
        # short runs here to avoid thousands of tiny random Lustre reads.
        y = rng.integers(0, rows, 64)[:, None]
        x = rng.integers(0, cols - 7, 64)[:, None] + np.arange(8)
        valid = hdus["NINPUT"].data[y, x] > 0
        assert valid.any()
        assert np.array_equal(np.isfinite(hdus["SCI"].data[y, x]), valid)
        assert np.array_equal(hdus["EXPTIME"].data[y, x] > 0, valid)
    compact = {k: record[k] for k in ("shape", "bytes", "valid_pixels", "center", "gaia_refined",
                                     "model_registered", "rejected_samples", "sky_spline")}
    compact["file"] = product.name
    compact["maximum_wcs_round_trip_error_pixels"] = max(
        row["inverse_error_pixels"] for row in astrometry)
    compact["maximum_model_correction_pixels"] = max(
        row["max_correction_pixels"] for row in shared_astrometry)
    compact["excluded_inputs"] = excluded
    compact["astrometric_model"] = model
    if model == "SHRQSIB":
        compact["sibling_recovery"] = recovery
    overlap = directory / "overlap_astrometry.json"
    if not overlap.exists():
        overlap = original / "overlap_astrometry.json"
    compact["overlap_astrometry"] = [
        row for row in json.loads(overlap.read_text())
        if row["file"] not in excluded
    ]
    print(band.upper(), "verified", compact["valid_pixels"], "covered pixels", flush=True)
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--subset", action="append", default=[], metavar="BAND=DIRECTORY",
                        help="Use the subset directory for this band")
    parser.add_argument("--only", nargs="+", choices=BANDS, help="Verify only these bands")
    args = parser.parse_args()
    subsets = {band.lower(): Path(path) for band, path in (value.split("=", 1) for value in args.subset)}
    if set(subsets) - set(BANDS):
        parser.error("Unknown filter in --subset")
    reference = json.loads((args.run_directory / "reference_grid.json").read_text())
    report = {"environment": versions(), "reference_grid": reference, "bands": {}}
    for band in args.only or BANDS:
        original = args.run_directory / band
        report["bands"][band.upper()] = verify(subsets.get(band, original), band, reference, original)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
