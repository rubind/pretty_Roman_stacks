"""Render the four co-registered Orion preview planes as a false-color PNG."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


BANDS = ("F062", "F106", "F158", "F213")
# Equal signals in all four filters yield equal red, green, and blue.
PALETTE = np.array([
    [0.76, 0.00, 0.90],  # magenta
    [0.00, 0.85, 1.00],  # cyan
    [0.21, 1.00, 0.00],  # yellow-green
    [0.93, 0.05, 0.00],  # red
], dtype=np.float32)
PALETTE_PEAK = PALETTE.max(axis=1)


def load_previews(directory):
    previews = []
    reference_grid = None
    for band in BANDS:
        filename = directory / f"orion_{band.lower()}_tight_preview.npz"
        with np.load(filename) as packed:
            image = packed["science"]
            metadata = json.loads(packed["report"].item())
        grid = {key: metadata[key] for key in
                ("source_shape", "preview_shape", "block", "stride", "wcs")}
        if image.shape != tuple(grid["preview_shape"]) or metadata["band"] != band:
            raise ValueError(f"Unexpected preview shape or filter in {filename}")
        if reference_grid is not None and grid != reference_grid:
            raise ValueError(f"Preview grid differs in {filename}")
        reference_grid = grid
        previews.append(image)
    return np.stack(previews, axis=-1)


def stretch_color(signal):
    color = signal @ PALETTE
    peak = color.max(axis=-1)
    intensity = signal.mean(axis=-1, dtype=np.float32)
    soft, ceiling = np.percentile(intensity, [60, 99.5])
    if not 0 < soft < ceiling:
        raise ValueError("The common footprint has an invalid brightness range")
    brightness = np.arcsinh(intensity / soft) / np.arcsinh(ceiling / soft)
    factor = np.divide(np.clip(brightness, 0, 1), peak,
                       out=np.zeros_like(peak), where=peak > 0)
    return color, factor, (soft, ceiling)


def balance_bands(signal):
    # Use the visible nebular structure and exclude the brightest half-percent
    # of bins so stellar cores do not set the color balance.
    intensity = signal.mean(axis=-1, dtype=np.float32)
    low, high = np.percentile(intensity, [80, 99.5])
    sample = (intensity >= low) & (intensity <= high)
    sample_size = np.count_nonzero(sample)
    gains = np.ones(len(BANDS), dtype=np.float32)
    for _ in range(16):
        weighted = signal * gains
        _, factor, _ = stretch_color(weighted)
        contributions = (factor[sample] @ weighted[sample]) * PALETTE_PEAK / sample_size
        if np.any(contributions <= 0):
            raise ValueError("A filter has no positive signal in the balance sample")
        target = contributions.mean()
        if np.max(np.abs(contributions / target - 1)) < 0.01:
            return gains, contributions
        gains *= np.sqrt(target / contributions)
        gains /= np.exp(np.mean(np.log(gains)))
    raise ValueError("Could not balance mean brightness across the filters")


def render(previews, balance=False):
    common = np.isfinite(previews).all(axis=-1)
    raw = previews[common]
    if raw.size == 0:
        raise ValueError("The four previews have no common coverage")
    # Remove a constant faint-sky pedestal in each band and keep a common
    # physical scale (MJy/sr) for the remaining signal.
    pedestal = np.percentile(raw, 5, axis=0)
    signal = np.maximum(raw - pedestal, 0).astype(np.float32)
    balance_report = balance_bands(signal) if balance else None
    if balance_report is not None:
        signal *= balance_report[0]
    # The scalar factor normalizes the RGB hue and applies the same brightness
    # stretch to all three channels, preserving the RGB ratios.
    color, factor, stretch = stretch_color(signal)
    rgb = np.zeros((*common.shape, 3), dtype=np.uint8)
    rgb[common] = np.rint(255 * color * factor[:, None]).astype(np.uint8)
    return np.flipud(rgb), pedestal, stretch, int(common.sum()), balance_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preview_directory", type=Path)
    parser.add_argument("output_png", type=Path)
    parser.add_argument("--balance", action="store_true",
                        help="balance mean display brightness in the bright nebula")
    args = parser.parse_args()

    rgb, pedestal, stretch, coverage, balance_report = render(
        load_previews(args.preview_directory), balance=args.balance
    )
    Image.fromarray(rgb).save(args.output_png)
    print(f"{rgb.shape[1]} × {rgb.shape[0]} pixels. Common coverage {coverage} bins.")
    for band, level in zip(BANDS, pedestal):
        print(f"{band} display pedestal {level:.4f} MJy/sr")
    print(f"Asinh softening {stretch[0]:.4f} and white point {stretch[1]:.4f}")
    if balance_report is not None:
        gains, contributions = balance_report
        for band, gain, contribution in zip(BANDS, gains, contributions):
            print(f"{band} display gain {gain:.3f}, mean brightness contribution {contribution:.5f}")


if __name__ == "__main__":
    main()
