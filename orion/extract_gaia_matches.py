"""Collect accepted Orion Gaia matches in Roman telescope coordinates."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv
import json
import multiprocessing
import os
from pathlib import Path
import warnings

import asdf
from asdf.exceptions import AsdfConversionWarning, AsdfPackageVersionWarning
from astropy.table import Table
from astropy.time import Time
import numpy as np

from gaia_relaxed_fit import fit_near_archive
from ngc300_vertical_core import DQ_BITS
from stack_six_bands import science_scale

warnings.filterwarnings("ignore", category=AsdfPackageVersionWarning)
warnings.filterwarnings("ignore", category=AsdfConversionWarning)


def extract(task):
    record, expected = task
    name = Path(record["path"]).name
    with asdf.open(record["path"], lazy_load=True) as model:
        image = model["roman"]
        meta = image["meta"]
        wcs = meta["wcs"]
        epoch = Time(meta["exposure"]["start_time"])
        science = np.asarray(image["data"], dtype=np.float32)
        bad = ((np.asarray(image["dq"]) & DQ_BITS) != 0) | ~np.isfinite(science)
        height, width = science.shape
        cx, cy = (width-1)/2, (height-1)/2
        lon, lat = wcs(cx, cy)
        nearby = ((RA - lon)**2 + (DEC - lat)**2) < .25**2
        _, _, matches, stats = fit_near_archive(
            science * science_scale(image), bad, wcs, epoch, CATALOG[nearby]
        )
        if len(matches) != expected:
            raise ValueError(f"{name} returned {len(matches)} matches, expected {expected}")
        frame = next(value for value in wcs.available_frames if value.lower() == "v2v3")
        telescope = wcs.get_transform(wcs.input_frame, frame)
        observed = np.column_stack(telescope(matches["observed_x"], matches["observed_y"]))
        x, y = wcs.invert(matches["ra_epoch"], matches["dec_epoch"], with_bounding_box=False)
        nominal = np.column_stack(telescope(x, y))
        assert nominal.shape == observed.shape == (len(matches), 2)
        assert np.isfinite(nominal).all() and np.isfinite(observed).all()
        return {"name": name, "exposure": name.split("_wfi")[0], "sca": record["detector"],
                "center": list(telescope(cx, cy)), "position": observed.tolist(),
                "correction": (nominal-observed).tolist(),
                "gaia_ids": np.asarray(matches["source_id"], dtype=np.int64).tolist()}


def main():
    global CATALOG, RA, DEC
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("band")
    parser.add_argument("--part", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    band, part = args.band.lower(), args.part
    records = json.loads(args.grid.read_text())["inputs"]
    with args.audit.open() as stream:
        expected = {r["name"]: int(r["matches"]) for r in csv.DictReader(stream)
                    if r["accepted"] == "True"}
    tasks = [(r, expected[Path(r["path"]).name]) for r in records
             if Path(r["path"]).name in expected][part::4]
    CATALOG = Table.read(args.catalog, format="ascii.csv")
    RA, DEC = np.asarray(CATALOG["ra"]), np.asarray(CATALOG["dec"])
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / Path(f"matches_{band}_{part}.jsonl")
    seen = set()
    if target.exists():
        seen = {json.loads(line)["name"] for line in target.read_text().splitlines()}
    tasks = [task for task in tasks if Path(task[0]["path"]).name not in seen]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)),
                             mp_context=multiprocessing.get_context("fork")) as workers, \
            target.open("a", buffering=1) as stream:
        for index, result in enumerate(workers.map(extract, tasks, chunksize=3), 1):
            stream.write(json.dumps(result) + "\n")
            if index % 20 == 0 or index == len(tasks):
                print(target.name, index, "of", len(tasks), "new detector inputs", flush=True)
    target.with_suffix(".complete").touch()


if __name__ == "__main__":
    main()
