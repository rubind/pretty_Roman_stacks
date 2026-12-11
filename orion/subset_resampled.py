"""Create a new Orion work directory from an already resampled band."""
import argparse
import json
from pathlib import Path

BATCHES = 12


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--drop", action="append", required=True, help="Exact input ASDF basename")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if output == source:
        raise ValueError("Use a different directory for the subset")
    excluded = set(args.drop)
    grid = read(source / "grid.json")
    inputs = {r["path"]: r for r in grid["inputs"]}
    dropped = [r for path, r in inputs.items() if Path(path).name in excluded]
    if len(dropped) != len(excluded):
        raise ValueError("One or more exclusions do not identify exactly one input")
    drop_paths = {r["path"] for r in dropped}
    kept = [r for r in grid["inputs"] if r["path"] not in drop_paths]
    batches = [read(source / "tiles" / f"batch_{index:02}.json") for index in range(BATCHES)]
    original_tiles = [t for batch in batches for t in batch]
    if len(original_tiles) != len(inputs) or {t["input"] for t in original_tiles} != set(inputs):
        raise ValueError("Source tile batches do not match its grid")
    for tile in original_tiles:
        if tile["input"] not in drop_paths and not Path(tile["output"]).is_file():
            raise FileNotFoundError(tile["output"])

    provenance = {"source": str(source), "excluded": sorted(excluded)}
    marker = output / "subset.json"
    if marker.exists() and read(marker) != provenance:
        raise ValueError("Output directory belongs to a different subset")
    if (output / "stack_report.json").exists():
        raise FileExistsError("The subset stack is already complete")

    output_tiles = output / "tiles"
    output_tiles.mkdir(parents=True, exist_ok=True)
    save(marker, provenance)
    for index, batch in enumerate(batches):
        save(output_tiles / f"batch_{index:02}.json", [t for t in batch if t["input"] not in drop_paths])
    grid.update(inputs=kept, model_registered=len(kept),
                gaia_refined=sum(r["astrometry"]["independently_matched"] for r in kept))
    save(output / "grid.json", grid)
    print(f"{len(kept)} existing tiles indexed. Excluded {', '.join(sorted(excluded))}.", flush=True)


if __name__ == "__main__":
    main()
