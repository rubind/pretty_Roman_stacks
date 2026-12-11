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


def verify(directory, band, reference):
    record = json.loads((directory / "stack_report.json").read_text())
    grid = json.loads((directory / "grid.json").read_text())
    product = directory / f"orion_{band}_stack.fits"
    assert product.stat().st_size == record["bytes"]
    assert record["astrometric_model"] == "SHAREDQ" and record["model_registered"] == 432
    assert grid["wcs_header"] == reference["wcs_header"] and grid["shape"] == reference["shape"]
    with fits.open(product, memmap=True) as hdus:
        assert [h.name for h in hdus] == list(PLANES)
        for h in hdus:
            assert h.header["BITPIX"] == PLANES[h.name]
            assert h.header["ASTMODEL"] == "SHAREDQ" and h.header["NMODEL"] == 432
            assert h.header["FILTER"] == band.upper() and list(h.shape) == reference["shape"]
            assert all(h.header[k] == v for k, v in reference["wcs_header"].items())
            assert h.header["CHECKSUM"] != "0000000000000000" and "DATASUM" in h.header
        assert hdus["SCI"].header["BUNIT"] == "MJy/sr"
        assert hdus["EXPTIME"].header["BUNIT"] == "s"
        rng = np.random.default_rng(20261210)
        rows, cols = reference["shape"]
        y = rng.integers(0, rows, 4096)
        x = rng.integers(0, cols, 4096)
        valid = hdus["NINPUT"].data[y, x] > 0
        assert np.array_equal(np.isfinite(hdus["SCI"].data[y, x]), valid)
        assert np.array_equal(hdus["EXPTIME"].data[y, x] > 0, valid)
    compact = {k: record[k] for k in ("shape", "bytes", "valid_pixels", "center", "gaia_refined",
                                     "model_registered", "rejected_samples", "sky_spline")}
    compact["file"] = product.name
    compact["maximum_wcs_round_trip_error_pixels"] = max(
        r["astrometry"]["inverse_error_pixels"] for r in grid["inputs"])
    compact["maximum_model_correction_pixels"] = max(
        r["astrometry"]["max_correction_pixels"] for r in grid["inputs"])
    compact["overlap_astrometry"] = json.loads((directory / "overlap_astrometry.json").read_text())
    print(band.upper(), "verified", compact["valid_pixels"], "covered pixels", flush=True)
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = json.loads((args.run_directory / "reference_grid.json").read_text())
    report = {"environment": versions(), "reference_grid": reference, "bands": {}}
    for band in BANDS:
        report["bands"][band.upper()] = verify(args.run_directory / band, band, reference)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
