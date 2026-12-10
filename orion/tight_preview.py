"""Create a robust downsampled SCI-only diagnostic from a full Orion FITS."""
import json
from pathlib import Path
import sys
import warnings

from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

band = sys.argv[1].lower()
block, stride = 48, 6
samples_per_block = block // stride
source = Path(f'orion_{band}_stack.fits')
output = Path(f'orion_{band}_tight_preview.npz')
with fits.open(source, memmap=True) as hdus:
    image = hdus['SCI'].data
    height, width = image.shape
    rows, cols = (height + block - 1) // block, (width + block - 1) // block
    preview = np.full((rows, cols), np.nan, dtype=np.float32)
    origin = stride // 2
    for row in range(0, rows, 16):
        stop = min(row + 16, rows)
        chunk = image[row*block + origin:stop*block:stride, origin::stride]
        packed = np.full(((stop-row)*samples_per_block, cols*samples_per_block), np.nan, np.float32)
        packed[:chunk.shape[0], :chunk.shape[1]] = chunk
        by_block = packed.reshape(stop-row, samples_per_block, cols, samples_per_block)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='All-NaN slice encountered')
            preview[row:stop] = np.nanmedian(by_block, axis=(1, 3))
    assert np.isfinite(preview).any()
    thresholds = np.nanpercentile(preview, [1, 5, 10, 20, 30, 40, 45, 50, 60, 70, 95])
    data = dict(band=band.upper(), source=source.name, block=block, stride=stride,
                source_shape=[height, width], preview_shape=[rows, cols],
                thresholds=thresholds.tolist(), wcs=dict(WCS(hdus['SCI'].header).to_header()))
    temp = output.with_suffix('.partial.npz')
    np.savez_compressed(temp, science=preview, report=json.dumps(data))
    temp.replace(output)
    print('PREVIEW READY', output, thresholds, flush=True)
