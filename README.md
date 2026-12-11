# Roman Orion mosaics

Four separate mosaics of the Orion Nebula from Roman WFI program 1083. F062, F106, F158, and F213 share the same north-up TAN pixel grid. The pipeline starts from the public MAST Level-2 `*_cal.asdf` products, applies a common Gaia-based focal-plane correction, matches relative sky backgrounds, and combines the images in surface-brightness units.

| Band | Pointings and dithers | Detector images | Nominal exposure time per SCA sequence |
| --- | ---: | ---: | ---: |
| F062 | 24 | 432 | 7,058.63 s |
| F106 | 24 | 432 | 7,058.63 s |
| F158 | 24 | 432 | 7,058.63 s |
| F213 | 24 | 432 | 7,058.63 s |

The [cleaned F062 and F213 reruns](orion/RUN_20261210.md#cleaned-f062-and-f213-reruns) each use 431 inputs after excluding one misregistered detector image per band.

The per-pixel depth depends on coverage, DQ, and clipping. Use the `EXPTIME` extension for the actual depth. The fixed reference grid is **74,884 × 71,694** pixels at **0.110 arcsec/pixel**.

- [Pipeline details and reproduction commands](orion/PIPELINE.md)
- [MAST input manifests, FITS WCS header, and fitted alignment model](orion/data/)
- [Koa submission script](orion/submit_restack.sh)
