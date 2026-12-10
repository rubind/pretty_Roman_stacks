"""Obtain and index one band of the public Orion MAST Level-2 products."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import warnings

import asdf
from asdf.exceptions import AsdfConversionWarning, AsdfPackageVersionWarning

from stack_six_bands import science_scale

warnings.filterwarnings("ignore", category=AsdfPackageVersionWarning)
warnings.filterwarnings("ignore", category=AsdfConversionWarning)


def asdf_image(path):
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    with path.open("rb") as stream:
        return stream.read(5) == b"#ASDF"


def prepare(task):
    entry, work = task
    path = work / Path(entry["file"]).name
    if not asdf_image(path):
        partial = path.with_suffix(".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                        "--connect-timeout", "20", "--max-time", "480", "--retry", "5",
                        "--output", str(partial), entry["url"]], check=True)
        if not asdf_image(partial):
            raise ValueError(f"Invalid downloaded ASDF {path.name}")
        partial.replace(path)
    with asdf.open(path, lazy_load=True) as source:
        image = source["roman"]
        meta = image["meta"]
        band = str(meta["instrument"]["optical_element"])
        detector = str(meta["instrument"]["detector"]).upper()
        duration = float(meta["exposure"]["exposure_time"])
        if band != entry["filter"] or detector != entry["detector"].upper() or abs(duration-entry["duration"]) >= .01:
            raise ValueError(f"MAST input disagrees with the manifest: {path.name}")
        scale = science_scale(image)
        shape = list(image["data"].shape)
    stat = path.stat()
    return {"path": str(path.resolve()), "filter": band, "detector": detector,
            "exposure_time": duration, "shape": shape, "scale": scale, "sky_mjysr": 0.,
            "min_good_weight": .25, "signature": f"{stat.st_size}:{stat.st_mtime_ns}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reference_grid", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    grid = json.loads(args.reference_grid.read_text())
    raw = args.work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        records = list(workers.map(prepare, [(entry, raw) for entry in manifest]))
    grid["inputs"] = sorted(records, key=lambda record: record["path"])
    temp = args.work / "input_grid.tmp"
    temp.write_text(json.dumps(grid, indent=2) + "\n")
    temp.replace(args.work / "input_grid.json")
    print(f"Indexed {len(records)} Level-2 images in {args.work}", flush=True)


if __name__ == "__main__":
    main()
