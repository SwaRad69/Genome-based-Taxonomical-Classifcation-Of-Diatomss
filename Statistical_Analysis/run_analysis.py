"""Rebuild the comparative analysis from read-only benchmark artifacts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_inputs import (DNABERT, MODELS, SAMPLING, THRESHOLDS,
                              collect_results, experiment, require, verify_dnabert)
from paired_statistics import bootstrap_ci, holm, macro_f1, mcnemar, permutation_test

SEED = 42
DRAWS = 10_000
ALPHA = 0.05
ROOT = Path(__file__).resolve().parent.parent

PREDICTION_EVIDENCE = {
    "Random Forest": ("No serialized final forest or row-level predictions; the notebook "
                      "preserves only aggregate scores and uses relative CSV paths."),
    "XGBoost": ("The notebook's executed section exported test IDs, predictions, probabilities and "
                "final UBJ models, but the export directory was unavailable to this audit."),
    "Naive Bayes": ("The notebook's executed section exported test IDs, predictions and probabilities; "
                    "the export directory was unavailable and no final estimator was serialized."),
    "DNABERT-S": "Saved final predictions, ordered probabilities and checksummed classifier bundle.",
}
FITTING = {
    "Random Forest": ("Training-only successive halving and sampling; stateless row-level features, "
                      "no early stopping. Dataset identity and split are not recorded in the final run."),
    "XGBoost": ("Training-only resampling and fixed-round final fit; no final early stopping. "
                "Historical winners used full-dataset CV with uncapped oversampling."),
    "Naive Bayes": ("Training-only sampling and MinMax fitting when applicable. Historical "
                    "model type and parameters selected on the full dataset."),
    "DNABERT-S": ("Frozen row-wise encoder; training-only resampling and inner selection of MLP "
                  "hyperparameters and epoch budget verified against the saved split and folds."),
}


def comparison_plan():
    for t in THRESHOLDS:
        for model in MODELS[:-1]:
            for s in SAMPLING:
                yield "H1", t, "DNABERT-S", s, model, s
    for t in THRESHOLDS:
        for model in MODELS:
            for s in ("SMOTE", "KDE"):
                yield "H2", t, model, s, model, "Original"
    for t in THRESHOLDS:
        for model in MODELS:
            yield "H3", t, model, "KDE", model, "SMOTE"


def build_alignment(reference, test_results):
    scores = test_results.set_index(["dataset", "model", "sampling"])
    require(scores.index.is_unique, "Duplicate held-out result for one experiment")
    rows = []
    for h, threshold, model_a, sample_a, model_b, sample_b in comparison_plan():
        dataset = f"Min{threshold}"
        paired = model_a == model_b == "DNABERT-S"
        models = {model_a, model_b}
        missing = "; ".join(m for m in MODELS if m in models and m != "DNABERT-S")
        historical = bool(models & {"Naive Bayes", "XGBoost"})
        if paired:
            version = "Verified against saved benchmark fingerprint"
        elif "Random Forest" in models:
            version = "Random Forest run fingerprint unavailable"
        else:
            version = "Matching reference required by notebook code; saved split exports unavailable"
        source_a, source_b = (scores.loc[(dataset, m, s), "source"]
                              for m, s in ((model_a, sample_a), (model_b, sample_b)))
        check = reference[threshold]
        rows.append({
            "comparison_id": f"{h}-{dataset}-{model_a}-{sample_a}-vs-{model_b}-{sample_b}",
            "hypothesis": h, "dataset": dataset, "model_a": model_a, "sampling_a": sample_a,
            "model_b": model_b, "sampling_b": sample_b,
            "validity": "eligible_paired_exploratory" if paired else "skipped_unverified_pairing",
            "n_matched_test": check["n_reference_test"] if paired else None,
            "same_test_ids_and_rows_verified": paired,
            "ground_truth_verified": paired,
            "class_mapping_verified": paired,
            "dataset_version_evidence": version,
            "identifiers_checked": "Sample_ID, original row, accession and sequence hash" if paired else "",
            "duplicate_ids_in_a": 0 if model_a == "DNABERT-S" else None,
            "duplicate_ids_in_b": 0 if model_b == "DNABERT-S" else None,
            "same_evaluation_protocol": ("Verified shared DNABERT-S outer split and inner folds"
                                         if paired else "Nominal stratified 80/20; pairing unverified"),
            "historical_selection_exposed_test_rows": historical,
            "missing_prediction_sources": missing,
            "prediction_evidence_a": PREDICTION_EVIDENCE[model_a],
            "prediction_evidence_b": PREDICTION_EVIDENCE[model_b],
            "fitting_protocol_a": FITTING[model_a], "fitting_protocol_b": FITTING[model_b],
            "metrics_source_a": source_a, "metrics_source_b": source_b,
            "prediction_source_a": prediction_source(threshold, model_a, sample_a),
            "prediction_source_b": prediction_source(threshold, model_b, sample_b),
            **check,
        })
    frame = pd.DataFrame(rows)
    frame["n_matched_test"] = frame.n_matched_test.astype("Int64")
    for col in ("duplicate_ids_in_a", "duplicate_ids_in_b"):
        frame[col] = frame[col].astype("Int64")
    return frame


def prediction_source(threshold, model, sampling):
    if model == "DNABERT-S":
        return (DNABERT / "experiments" / experiment(threshold, sampling)
                / "heldout_predictions.csv").as_posix()
    return "Unavailable"


def evaluate_hypotheses(alignment, test_results, predictions, cluster_ids):
    scores = test_results.set_index(["dataset", "model", "sampling"])["F1_macro"]
    records = []
    for row in alignment.itertuples(index=False):
        a, b = ((row.dataset, m, s) for m, s in (
            (row.model_a, row.sampling_a), (row.model_b, row.sampling_b)))
        reported_a, reported_b = float(scores[a]), float(scores[b])
        result = {
            "comparison_id": row.comparison_id, "hypothesis": row.hypothesis,
            "dataset": row.dataset, "model_a": row.model_a, "sampling_a": row.sampling_a,
            "model_b": row.model_b, "sampling_b": row.sampling_b,
            "validity": row.validity, "n_matched_test": row.n_matched_test,
            "macro_f1_a": reported_a, "macro_f1_b": reported_b,
            "reported_macro_f1_difference": reported_a - reported_b,
            "paired_macro_f1_difference": np.nan, "bootstrap_ci_low": np.nan,
            "bootstrap_ci_high": np.nan, "cluster_bootstrap_ci_low": np.nan,
            "cluster_bootstrap_ci_high": np.nan, "permutation_p_raw": np.nan,
            "permutation_p_holm": np.nan, "both_correct": None, "a_only_correct": None,
            "b_only_correct": None, "both_incorrect": None, "mcnemar_p_raw": np.nan,
            "mcnemar_p_holm": np.nan, "primary_decision": "Not tested",
            "mcnemar_decision": "Not tested",
            "historical_selection_exposed_test_rows": row.historical_selection_exposed_test_rows,
        }
        if row.validity == "eligible_paired_exploratory":
            t = int(row.dataset.removeprefix("Min"))
            truth, pred_a = predictions[t, row.sampling_a]
            truth_b, pred_b = predictions[t, row.sampling_b]
            require(np.array_equal(truth, truth_b) and len(truth) == row.n_matched_test,
                    f"{row.comparison_id}: inconsistent aligned predictions")
            f1_a, f1_b = (macro_f1(truth, pred, row.classes) for pred in (pred_a, pred_b))
            require(np.allclose([f1_a, f1_b], [reported_a, reported_b]),
                    f"{row.comparison_id}: reported scores differ from aligned predictions")
            low, high = bootstrap_ci(truth, pred_a, pred_b, row.classes, draws=DRAWS, seed=SEED)
            both, a_only, b_only, neither, secondary = mcnemar(truth, pred_a, pred_b)
            result.update(
                macro_f1_a=f1_a, macro_f1_b=f1_b, paired_macro_f1_difference=f1_a - f1_b,
                bootstrap_ci_low=low, bootstrap_ci_high=high,
                permutation_p_raw=permutation_test(
                    truth, pred_a, pred_b, row.classes, draws=DRAWS, seed=SEED),
                both_correct=both, a_only_correct=a_only, b_only_correct=b_only,
                both_incorrect=neither, mcnemar_p_raw=secondary,
            )
            if t in cluster_ids and row.near_test_test_cross_species_pairs == 0:
                low, high = bootstrap_ci(truth, pred_a, pred_b, row.classes, draws=DRAWS,
                                         seed=SEED, clusters=cluster_ids[t])
                result.update(cluster_bootstrap_ci_low=low, cluster_bootstrap_ci_high=high)
        records.append(result)
    frame = pd.DataFrame(records)
    for raw, adjusted, decision in (
        ("permutation_p_raw", "permutation_p_holm", "primary_decision"),
        ("mcnemar_p_raw", "mcnemar_p_holm", "mcnemar_decision"),
    ):
        tested = frame[raw].notna()
        frame.loc[tested, adjusted] = holm(frame.loc[tested, raw].to_numpy())
        frame.loc[tested, decision] = np.where(
            frame.loc[tested, adjusted] <= ALPHA, "Reject the null hypothesis",
            "Fail to reject the null hypothesis")
    for col in ("n_matched_test", "both_correct", "a_only_correct", "b_only_correct", "both_incorrect"):
        frame[col] = frame[col].astype("Int64")
    return frame


def prepare_inputs(root=ROOT, data_dir=None):
    test, cv = collect_results(root)
    reference, predictions, cluster_ids = verify_dnabert(root, test, cv, data_dir)
    return test, cv, build_alignment(reference, test), predictions, cluster_ids


def export_results(output, test, cv, alignment, hypotheses):
    from analysis_figures import publish_figures

    output.mkdir(parents=True, exist_ok=True)
    for filename, frame in (
        ("consolidated_test_results.csv", test), ("consolidated_cv_results.csv", cv),
        ("prediction_alignment_audit.csv", alignment), ("hypothesis_test_results.csv", hypotheses),
    ):
        frame.to_csv(output / filename, index=False, na_rep="NA", float_format="%.12g")
    publish_figures(test, hypotheses, output / "figures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Optional directory of original reference CSVs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Statistical_Analysis")
    args = parser.parse_args()
    test, cv, alignment, predictions, clusters = prepare_inputs(data_dir=args.data_dir)
    hypotheses = evaluate_hypotheses(alignment, test, predictions, clusters)
    export_results(args.output_dir, test, cv, alignment, hypotheses)
    print(f"{len(test)} held-out rows, {len(cv)} CV rows, "
          f"{hypotheses.permutation_p_raw.count()} of {len(hypotheses)} comparisons tested.")


if __name__ == "__main__":
    main()
