# Orion processing pipeline

## 1. Inputs and surface-brightness calibration

The input lists record the exact MAST Roman Level-2 CAL products, filter, SCA, start time, and nominal duration. There are 24 exposure groups and 18 SCAs per filter. The download code stages each ASDF file before renaming it, checks its ASDF signature, and validates the filter, detector, and exposure time against the manifest.

The stack uses the calibrated science and formal error arrays. For DN/s inputs whose photometric calibration supplies a valid conversion factor, it applies `meta.photometry.conversion_megajanskys` to both arrays. It keeps data that are already calibrated in MJy/sr on that scale. The code checks the available units and calibration status before applying the factor.

## 2. Gaia star measurements and shared focal-plane model

The Orion registration catalog comes from Gaia DR3 in a 1.7° cone centered at (83.82°, −5.3875°). Both proper-motion components are required. The adopted fit uses no Gaia G-magnitude or RUWE cut. Gaia positions are propagated from the catalog epoch to the start of each Roman exposure using proper motion. The propagation omits parallax.

Image source detection uses a Gaussian-background high-pass image, DAOStarFinder at 4.5 times a robust noise estimate, a 2.5-pixel FWHM, and a local positive-flux centroid on the original science image. Bad pixels and their immediate neighborhoods are excluded. Mutual nearest pairs within 1.75 native pixels seed a robust affine fit. The fit clips pair residuals at 0.75 pixel and requires at least eight matches across at least two detector quadrants. The maximum permitted affine correction is three pixels at any detector corner. The fit checks RMS ≤0.6 pixel, held-out median ≤0.5 pixel and held-out 90th percentile ≤1.0 pixel. A second search with a three-pixel initial radius recovered none of the six remaining failures.

The final model uses the star measurements from the 1,722 detector images that passed these checks. The individual affine fits screen the matches. One model per filter then predicts the correction to add in the Roman telescope V2/V3 frame:

```
correction(u, v, exposure, SCA)
  = quadratic(u, v) + pointing_shift[exposure] + fixed_offset[SCA]
```

Each component has the basis `1, u, v, u², uv, v²`, with normalized telescope coordinates. Each pointing and each physical SCA gets a two-component translation. The per-exposure shifts and per-SCA offsets each sum to zero over their fitted groups. The robust fit uses equal total base weight per detector image and radial Huber weighting with a 0.10-pixel transition. The same correction field applies continuously across each SCA, and the six model-only images borrow the pointing shift inferred from the other SCAs in their exposure.

The archived model includes validation in which the shared terms are learned from other exposures and the held exposure's pointing shift is fit with the other SCAs. Median star residuals are 0.0653, 0.0733, 0.0686, and 0.0681 pixel for F062 through F213. The model supplies all 1,728 corrections. The largest evaluated detector-corner shift was about 0.259 pixel.

The registration stage inserts the correction after the archive GWCS V2/V3 frame, numerically fits the near-identity inverse over each detector, and checks a separate forward/inverse grid after ASDF serialization. Native science pixel values are resampled only in the following stage. The archived pre-model alignment audit identifies the six model-only images. An overlap check compares the six against Gaia-identified stars measured in overlapping images, requiring detections of each reference star in at least two other images. The [recovery reruns](RUN_20261210.md#recovery-of-the-two-excluded-detector-images) use the same-exposure pointing solution for the two large-offset inputs and validate the result before resampling.

## 3. Shared output grid and masked resampling

All filters use the exact same TAN header, dimensions and reference pixel from [the reference grid](data/reference_grid.json). The output pixel scale is 0.110 arcsec. The registration stage derives updated per-image footprint bounds on that fixed grid.

Science pixels with `DO_NOT_USE` (1), `DEAD` (1024), or `HOT` (2048) are excluded. The `WARM` bit by itself is allowed. A WARM pixel still needs to pass the other DQ and finite-value checks. Resampling maps each output location through the corrected GWCS to native detector coordinates. Bilinear interpolation discards invalid contributors and renormalizes the remaining weights only when the usable weight is **strictly greater than 25%**. Variance uses the squares of the normalized weights.

## 4. Relative spline sky matching

The Orion processing retains the calibrated zero point and diffuse nebulosity. It fits additive corrections jointly from robust differences between the same sky cells in resampled exposures. Pixels enter overlap measurements without an object mask. The fit uses a tensor-product cubic spline in normalized detector coordinates, with 4 x-nodes and 5 y-nodes, and gives additional weight to detector-edge constraints.

The fitted mean spline coefficients sum to zero within each connected overlap component. Priors shrink the nodes toward zero and penalize curvature, with a looser curvature prior in the detector y direction. The fit is validated on held-out overlap cells, including detector edges. It applies 75% of the fitted correction if the edge score improves and the overall score degrades by at most 0.5%. Isolated images or bands whose fit fails the comparison retain a zero sky correction.

## 5. Stack and verify

Combine resampled, sky-matched samples with an exposure-time weighted mean. For pixels with at least five contributing samples, use iterative 5-sigma clipping around the median, with a MAD scale and a formal-noise floor. With fewer than five, use the available samples without clipping. The per-image sky shift is applied before clipping. Formal variance is propagated using squared exposure weights and supplied for pixels where all retained errors are valid.

| Plane | FITS storage | Meaning |
| --- | --- | --- |
| SCI | float32 | Exposure-weighted surface brightness in MJy/sr |
| ERR | float32 | Propagated formal uncertainty in MJy/sr |
| NINPUT | int16 | Number of retained input images |
| NREJECT | int16 | Number of samples rejected during clipping |
| EXPTIME | float64 | Sum of retained input exposure seconds |

The assembly stage verifies row and pixel accounting, extension shapes, the common WCS and sampled pixel coverage. It independently recomputes the weighted science, exposure and input count at 128 unclipped positions. Each HDU receives FITS CHECKSUM and DATASUM values. The final filename becomes visible after assembly succeeds.

The optional SCI-only exporter uses `fpack -g2 -q 0` for lossless GZIP_2 FITS tile compression without float quantization. It verifies the compressed checksums, WCS, float32 format, all finite pixel bit patterns and the NaN mask. A full-resolution SCI plane is about 21.47 GB uncompressed. A native-resolution cutout or uncompressed FITS can be easier to open in DS9.

## Reproduce the mosaics

The production run uses Koa Slurm, the `shared,kill-shared` partitions, and `$HOME/.conda/envs/stenv/bin/python`. Use Python 3.12 with NumPy, SciPy, Astropy, ASDF, GWCS, Photutils, Matplotlib, and the ASDF Astropy/GWCS/Roman schema packages needed to read these products. Downloads require `curl`; optional compression requires CFITSIO's `fpack`. See the [2026-12-10 run notes](RUN_20261210.md) for the model-only detector checks.

Set paths before running the commands below. Keep a fresh output directory per filter and per astrometric solution. The submitted stages are registration, tile resampling, sky fitting, slab reduction, and assembly. The script writes the Slurm IDs to `jobs.txt`.

```bash
repo=/path/to/pretty_Roman_stacks
work="$HOME/koa_scratch/orion_reproduction"
export ORION_PYTHON="$HOME/.conda/envs/stenv/bin/python"

for band in F062 F106 F158 F213; do
    lower=$(printf '%s' "$band" | tr '[:upper:]' '[:lower:]')
    "$ORION_PYTHON" "$repo/orion/download_and_index.py" \
        "$repo/orion/data/orion_${lower}_manifest.json" \
        "$repo/orion/data/reference_grid.json" "$work/input_$lower"
    bash "$repo/orion/submit_restack.sh" "$band" \
        "$work/input_$lower/input_grid.json" \
        "$repo/orion/data/shared_model.json" "$work/$lower"
done
```

On Koa the ASDF environment may be executable only on compute nodes. In that case run `download_and_index.py` in a compute allocation or submit it as its own batch step before submitting the restack. Existing indexed inputs can be reused by passing the original `grid.json` as the second argument to `submit_restack.sh`.

The release-independent `gaia_relaxed_fit.py` describes the match-screening pass, and `fit_shared_sca_offsets.py` fits and cross-validates the model using JSONL star measurements from [the extraction stage](extract_gaia_matches.py). The published model and reference grid are sufficient to replay the aligned production mosaics. The Koa run stores the batch logs, tile sidecars, `sky_spline.json`, and `stack_report.json` in each band's scratch directory.

### References

- [Roman WFI coordinate systems](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/coordinate-systems)
- [STScI Roman exposure pipeline](https://roman-docs.stsci.edu/data-handbook/roman-wfi-data-pipelines/exposure-pipeline)
- [ESA Gaia DR3 Archive](https://gea.esac.esa.int/archive/)
- [CFITSIO fpack and funpack](https://heasarc.gsfc.nasa.gov/docs/software/fitsio/fpack/fpack.html)

### Refit the archived Gaia model

The replay ships with the detector-match acceptance report and the six model-only detector geometries. The geometry files named `v23_f*.json` contain only the model-only detector records needed to generate their predicted corrections in the model report. The input grids must already exist. Run matching and fitting in the same Python environment as registration.

```bash
scripts="$repo/orion"
mkdir -p "$work/gaia" "$work/matches"
(cd "$work/gaia" && "$ORION_PYTHON" "$scripts/get_catalog.py")

for band in f062 f106 f158 f213; do
    for part in 0 1 2 3; do
        "$ORION_PYTHON" "$scripts/extract_gaia_matches.py" \
            "$work/input_$band/input_grid.json" "$work/gaia/gaia_pm_nog.csv" \
            "$scripts/data/orion_gaia_relaxed_results.csv" "$work/matches" "$band" --part "$part"
    done
done

"$ORION_PYTHON" "$scripts/fit_shared_sca_offsets.py" \
    "$work/matches" "$scripts/data" "$work/refit_model.json"
```

The four match partitions per band write disjoint JSONL files and can run concurrently. Each file records the Gaia source IDs, measured focal-plane positions, and target-minus-measured corrections in V2/V3 arcseconds. The fitter holds out complete exposures for its shared terms and obtains the test pointing shift from the other SCAs in that exposure. For a model-only overlap check, use `check_overlap_astrometry.py GRID MATCHES_DIR BAND OUTPUT_JSON` after registration.
