"""Fit and validate the shared Roman focal-plane polynomial and SCA offsets."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

BANDS = ("f062", "f106", "f158", "f213")
ARCSEC_PER_PIXEL = .11
HUBER_PIXELS = .10
EXPECTED = (431, 431, 430, 430)


def length(values):
    return np.linalg.norm(values, axis=-1)


def polynomial(xy):
    u, v = xy.T
    return np.column_stack((np.ones(len(u)), u, v, u*u, u*v, v*v))


def sum_zero_codes(indices, count):
    code = np.eye(count)[indices, :-1]
    code[indices == count-1] = -1
    return code


def unpack_offsets(coefficients, names):
    coefficients = np.vstack((coefficients, -coefficients.sum(axis=0)))
    return {name: (value * ARCSEC_PER_PIXEL).tolist() for name, value in zip(names, coefficients)}


def robust_fit(design, target, base_weight):
    weight = base_weight.copy()
    for _ in range(15):
        transpose = design.T * weight
        coef = np.linalg.solve(transpose @ design, transpose @ target)
        distance = length(target - design @ coef)
        new_weight = base_weight * np.minimum(1, HUBER_PIXELS / np.maximum(distance, 1e-10))
        if np.max(np.abs(new_weight - weight)) < 1e-5 * np.max(base_weight):
            break
        weight = new_weight
    return coef


def fit_model(basis, sca_ids, exp_ids, target, weights, scas, fixed_offsets):
    exposures, compact_ids = np.unique(exp_ids, return_inverse=True)
    exposure_design = sum_zero_codes(compact_ids, len(exposures))
    design = np.column_stack((basis, exposure_design))
    if fixed_offsets:
        design = np.column_stack((design, sum_zero_codes(sca_ids, scas)))
    return exposures, robust_fit(design, target, weights)


def score(detectors):
    residual = np.concatenate(list(detectors.values()))
    median_per_detector = np.median([np.median(v) for v in detectors.values()])
    return {"star_median_pixel": float(np.median(residual)),
            "star_p90_pixel": float(np.percentile(residual, 90)),
            "median_detector_median_pixel": float(median_per_detector),
            "fraction_over_0p25_pixel": float(np.mean(residual > .25)),
            "detectors": len(detectors), "matches": len(residual)}


def evaluate(basis, sca_ids, exp_ids, obs, weights, names, sca_count):
    metrics = {label: {} for label in ("quadratic", "fixed_sca", "local_offset")}
    translations = np.ones((len(obs), 1))
    sca_design = sum_zero_codes(sca_ids, sca_count)
    for held_exposure in np.unique(exp_ids):
        is_held = exp_ids == held_exposure
        in_train = ~is_held
        # Both the focal-plane model and the fixed SCA offsets are learned
        # from exposures other than the one being tested.
        for label, fixed_offsets in (("quadratic", False), ("fixed_sca", True)):
            train, coeff = fit_model(basis[in_train], sca_ids[in_train], exp_ids[in_train],
                                     obs[in_train], weights[in_train], sca_count, fixed_offsets)
            global_prediction = basis @ coeff[:6]
            if fixed_offsets:
                global_prediction += sca_design @ coeff[6+len(train)-1:]
            remainder = obs - global_prediction
            for sca in np.unique(sca_ids[is_held]):
                held_detector = is_held & (sca_ids == sca)
                other_scas = is_held & ~held_detector
                shift = robust_fit(translations[other_scas], remainder[other_scas],
                                   weights[other_scas])[0]
                residual = remainder[held_detector] - shift
                name = names[np.flatnonzero(held_detector)[0]]
                metrics[label][name] = length(residual)
                if label == "quadratic":
                    # Independently fitted translation for a detector image.
                    # Each star is tested with an offset fit to the other half.
                    half = np.arange(len(residual)) % 2 == 0
                    local = np.empty_like(residual)
                    for test in (half, ~half):
                        other = ~test
                        tweak = robust_fit(np.ones((other.sum(), 1)), residual[other],
                                           np.ones(other.sum()))[0]
                        local[test] = residual[test] - tweak
                    metrics["local_offset"][name] = length(local)
    return metrics


def analyze(rows, geometry):
    star_positions = []
    corrections = []
    image_names = []
    exposure_names = []
    sca_names = []
    image_weights = []
    for row in rows:
        count = len(row["position"])
        star_positions.extend(row["position"])
        corrections.extend(row["correction"])
        image_names.extend([row["name"]] * count)
        exposure_names.extend([row["exposure"]] * count)
        sca_names.extend([row["sca"]] * count)
        image_weights.extend([1/count] * count)
    positions = np.array(star_positions)
    target = np.array(corrections) / ARCSEC_PER_PIXEL
    weights = np.array(image_weights)
    all_exp, exp_ids = np.unique(exposure_names, return_inverse=True)
    all_sca, sca_ids = np.unique(sca_names, return_inverse=True)
    assert len(all_exp) == 24 and len(all_sca) == 18
    centers = np.array([np.median([row["center"] for row in rows if row["sca"] == sca], axis=0)
                        for sca in all_sca])
    origin = centers.mean(axis=0)
    scale = np.max(np.abs(centers - origin), axis=0)
    basis = polynomial((positions-origin)/scale)
    metrics = evaluate(basis, sca_ids, exp_ids, target, weights, image_names, len(all_sca))
    output = {label: score(residuals) for label, residuals in metrics.items()}
    output["n_accepted_scas"] = len(rows)
    output["origin_v2v3_arcsec"] = origin.tolist()
    output["scale_v2v3_arcsec"] = scale.tolist()
    output["basis"] = ["1", "u", "v", "u*u", "u*v", "v*v"]
    output["correction_units"] = "arcsec in V2, V3, to add to archive focal-plane coordinates"
    models = {}
    for label, fixed in (("quadratic", False), ("fixed_sca", True)):
        exposures, coef = fit_model(basis, sca_ids, exp_ids, target, weights, len(all_sca), fixed)
        exp_stop = 6 + len(exposures) - 1
        model = {
            "coefficients": (coef[:6] * ARCSEC_PER_PIXEL).tolist(),
            "exposure_offsets": unpack_offsets(coef[6:exp_stop], all_exp),
            "sca_offsets": unpack_offsets(coef[exp_stop:], all_sca) if fixed else {},
        }
        models[label] = model
    output["models"] = models
    fixed = models["fixed_sca"]
    offsets = {sca: value for sca, value in fixed["sca_offsets"].items()}
    sizes = {sca: float(length(np.array(value)) / ARCSEC_PER_PIXEL) for sca, value in offsets.items()}
    largest = max(sizes, key=sizes.get)
    output["sca_offset_median_pixel"] = float(np.median(list(sizes.values())))
    output["largest_sca_offset"] = [largest, sizes[largest]]
    output["failed_detector_predictions"] = {}
    for row in geometry:
        if row["delta_arcsec"] is not None:
            continue
        position = np.array(row["pos_arcsec"])
        design = polynomial((position - origin) / scale)
        correction = (design @ np.array(fixed["coefficients"]) +
                      fixed["sca_offsets"][row["sca"]] + fixed["exposure_offsets"][row["exposure"]])
        output["failed_detector_predictions"][row["name"]] = {
            "center_correction_v2v3_arcsec": correction[0].tolist(),
            "corner_max_pixel": float(np.max(length(correction[1:])) / ARCSEC_PER_PIXEL),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches_dir", type=Path)
    parser.add_argument("geometry_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = {}
    for band, expected in zip(BANDS, EXPECTED):
        files = sorted(args.matches_dir.glob(f"matches_{band}_*.jsonl"))
        rows = [json.loads(line) for file in files for line in file.read_text().splitlines()]
        assert len({row["name"] for row in rows}) == len(rows) == expected
        geometry = json.loads((args.geometry_dir / f"v23_{band}.json").read_text())
        result = analyze(rows, geometry)
        output[band.upper()] = result
        for label in ("quadratic", "fixed_sca", "local_offset"):
            print(band, label, json.dumps(result[label]), flush=True)
        print(band, "SCA offsets", result["sca_offset_median_pixel"],
              result["largest_sca_offset"], flush=True)
        print(band, "predicted for failures", result["failed_detector_predictions"], flush=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(output, indent=2) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
