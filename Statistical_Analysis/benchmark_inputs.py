"""Read benchmark artifacts and verify provenance before computing any paired tests."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split


THRESHOLDS = (5, 10)
MODELS = ("Random Forest", "XGBoost", "Naive Bayes", "DNABERT-S")
SAMPLING = ("Original", "SMOTE", "KDE")
METRICS = ("Accuracy", "Precision_macro", "Recall_macro", "F1_macro",
           "Balanced_Accuracy", "MCC", "AUC_macro")
REFERENCES = {
    5: "9fcba8ca235a132119aba8c6ef7d4f7a44bbe24285b58434c708eb2a28eb572e",
    10: "5df4ff7fb61d787b493b84daf7e8f74f9fb7604b718c3caa59e94e0176cdbf5c",
}
DNABERT = Path("Deep_Learning_Benchmark/DNABERT_S/outputs/benchmark/71550d4f1e6d5803")
CLASSICAL = Path("Classical_Benchmark")
RF = CLASSICAL / "Random_Forest"
NB = CLASSICAL / "Naive_Bayes/nb_benchmark.ipynb"
XGB = CLASSICAL / "XGBoost/XGBoost_Benchmark_Results.ipynb"
IDENTIFIERS = ("Row_Index", "Accession", "Species", "Species_Label", "Sequence_SHA256")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def experiment(threshold, sampling):
    return f"Threshold{threshold}_{sampling}"


def notebook_tables(cell):
    for item in cell.get("outputs", []):
        html = "".join(item.get("data", {}).get("text/html", []))
        match = re.search(r"<table\b.*?</table>", html, re.DOTALL)
        if not match:
            continue
        table = ElementTree.fromstring(match.group())
        columns = [node.text for node in table.findall("thead/tr/th")][1:]
        values = [[node.text for node in row.findall("td")] for row in table.findall("tbody/tr")]
        yield pd.DataFrame(values, columns=columns)


def rows_by_experiment(frame):
    indexed = frame.set_index("Experiment")
    require(indexed.index.is_unique, "Duplicate result for one experiment")
    return indexed.to_dict("index")


def base_row(threshold, model, sampling):
    return {"dataset": f"Min{threshold}", "model": model, "sampling": sampling}


def numeric(value):
    return float(value) if value is not None else np.nan


def collect_results(root):
    dnabert = root / DNABERT
    rf_results = pd.read_csv(root / RF / "rf_final_tuned_results.csv")
    rf_results["Experiment"] = [experiment(t, s) for t, s in zip(rf_results.Threshold, rf_results.Sampling)]
    nb_cells, xgb_cells = (read_json(root / p)["cells"] for p in (NB, XGB))
    nb_historical, nb_cv, nb_test = notebook_tables(nb_cells[21])
    xgb_test, xgb_cv = notebook_tables(xgb_cells[63])
    xgb_historical, = notebook_tables(xgb_cells[37])
    xgb_historical["Experiment"] = [
        experiment(int(t), s) for t, s in zip(xgb_historical.Threshold, xgb_historical.Sampling)]
    heldout = dict(zip(MODELS, map(rows_by_experiment, (
        rf_results, xgb_test, nb_test, pd.read_csv(dnabert / "dnabert_s_final_tuned_results.csv"))),
        strict=True))
    cv = dict(zip(MODELS[1:], map(rows_by_experiment, (
        xgb_cv, nb_cv, pd.read_csv(dnabert / "dnabert_s_cv_selected_results.csv"))), strict=True))
    sources = dict(zip(MODELS, (
        str((RF / "rf_final_tuned_results.csv").as_posix()),
        f"{XGB.as_posix()} (cell 64, held-out display)",
        f"{NB.as_posix()} (cell 22, held-out display)",
        (DNABERT / "dnabert_s_final_tuned_results.csv").as_posix(),
    ), strict=True))
    cv_sources = dict(zip(MODELS[1:], (
        f"{XGB.as_posix()} (cell 64, CV display)",
        f"{NB.as_posix()} (cell 22, CV display)",
        (DNABERT / "dnabert_s_cv_selected_results.csv").as_posix(),
    ), strict=True))
    test_rows, cv_rows = [], []
    for threshold in THRESHOLDS:
        for model in MODELS:
            for sampling in SAMPLING:
                name = experiment(threshold, sampling)
                identity = base_row(threshold, model, sampling)
                raw = heldout[model][name]
                test_rows.append({
                    **identity, "classifier": raw.get("Model", model),
                    "test_n_reported": 733 if threshold == 5 else 497,
                    **{m: numeric(raw.get(m)) for m in METRICS},
                    "final_training_seconds": numeric(raw.get("Final_Training_Runtime_seconds")),
                    "final_resampling_seconds": numeric(raw.get("Final_Resampling_Runtime_seconds")),
                    "historical_selection_exposed_test_rows": model in ("XGBoost", "Naive Bayes"),
                    "metric_precision": {"XGBoost": "6 decimals", "Naive Bayes": "4 decimals"}
                    .get(model, "CSV precision"),
                    "source": sources[model],
                })
                if model == "Random Forest":
                    path = RF / f"rf_tuning_{name}.csv"
                    tuning = pd.read_csv(root / path)
                    selected = tuning.loc[
                        (tuning.n_resources == raw["n_estimators"])
                        & (tuning.param_max_depth.fillna(-1) ==
                           (-1 if pd.isna(raw["max_depth"]) else raw["max_depth"]))
                        & (tuning.param_max_features == raw["max_features"])
                        & (tuning.param_min_samples_split == raw["min_samples_split"])
                    ]
                    require(len(selected) == 1 and selected.rank_test_score.iloc[0] == 1
                            and np.isclose(selected.mean_test_score.iloc[0], raw["CV_F1_macro"]),
                            f"{name}: random forest winner could not be reconciled")
                    stats = {
                        "F1_macro_mean": selected.mean_test_score.iloc[0],
                        "F1_macro_std": selected.std_test_score.iloc[0],
                    }
                    protocol = "Training-only successive-halving winner"
                    source, folds, ddof = path.as_posix(), 5, 0
                else:
                    stats = cv[model][name]
                    protocol = ("Training-only tuning winner" if model == "DNABERT-S" else
                                "Training-only CV with full-dataset historical winners")
                    source, folds = cv_sources[model], int(stats["CV_Folds"])
                    ddof = 0 if model == "Naive Bayes" else 1
                cv_rows.append(cv_row(identity, protocol, "80% train partition", folds,
                                      ddof, stats, source))

    nb_selected = rows_by_experiment(nb_historical)
    xgb_selected = rows_by_experiment(xgb_historical)
    for threshold in THRESHOLDS:
        for sampling in SAMPLING:
            name = experiment(threshold, sampling)
            nb_log = nb_cells[4 + 2 * (list(SAMPLING).index(sampling) + 3 * (threshold == 10))]
            log = "".join("".join(item.get("text", [])) for item in nb_log["outputs"])
            selected = nb_selected[name]
            match = re.search(
                rf"^\s*{selected['Model']}\s+\S+\s+F1=([0-9.]+)\s+Acc=([0-9.]+)"
                r"\s+BalAcc=([0-9.]+)\s+MCC=([0-9.]+)\s+ROC_AUC=([0-9.]+)",
                log, flags=re.MULTILINE)
            require(match and float(match[1]) == float(selected["Historical_CV_F1_macro"]),
                    f"{name}: historical Naive Bayes winner could not be reconciled")
            historical_metrics = ("F1_macro", "Accuracy", "Balanced_Accuracy", "MCC", "AUC_macro")
            cv_rows.append(cv_row(base_row(threshold, "Naive Bayes", sampling),
                                  "Historical full-dataset tuning winner", "Full dataset", 5,
                                  np.nan, dict(zip((f"{m}_mean" for m in historical_metrics),
                                                   match.groups(), strict=True)),
                                  f"{NB.as_posix()} (historical experiment log and cell 22)"))
            cv_rows.append(cv_row(base_row(threshold, "XGBoost", sampling),
                                  "Historical full-dataset CV with early stopping", "Full dataset", 5,
                                  np.nan, {f"{m}_mean": xgb_selected[name].get(m) for m in METRICS},
                                  f"{XGB.as_posix()} (cell 38, historical CV display)"))
    return pd.DataFrame(test_rows), pd.DataFrame(cv_rows)


def cv_row(identity, protocol, partition, folds, ddof, stats, source):
    values = {f"{m}_{stat}": numeric(stats.get(f"{m}_{stat}"))
              for m in METRICS for stat in ("mean", "std")}
    return {
        **identity, "cv_protocol": protocol, "partition": partition, "cv_folds": folds,
        "sd_ddof": ddof, **values,
        "unavailable_columns": "; ".join(k for k, v in values.items() if pd.isna(v)),
        "source": source,
    }


def identity_join(reference, candidate, fields):
    """Return candidate in reference order only after a one-to-one identity check."""
    for name, table in (("split", reference), ("candidate", candidate)):
        ids = table["Sample_ID"]
        require(ids.notna().all() and ids.str.strip().ne("").all() and ids.is_unique,
                f"{name}: missing or duplicate Sample_ID")
    expected = reference.set_index("Sample_ID")
    supplied = candidate.set_index("Sample_ID")
    require(set(expected.index) == set(supplied.index), "Sample_ID sets differ")
    aligned = supplied.loc[expected.index]
    for field in fields:
        require(np.array_equal(expected[field], aligned[field]), f"Mismatch in {field}")
    return aligned


def verify_raw(root, item, split, data_dir):
    threshold = item.Threshold
    filename = f"merged_min{threshold}.csv"
    possible = (
        [Path(data_dir).expanduser() / filename] if data_dir else
        [root / RF / filename, root / "data_extraction/genbank_bold_french" / filename,
         root / filename, Path(item.Source)]
    )
    path = next((p for p in possible if p.is_file()), None)
    if path is None:
        require(data_dir is None, f"{filename} was not found in {data_dir}")
        return None
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ordered = [json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
               for record in raw[["Species", "Sequence"]].itertuples(index=False, name=None)]
    require(sha256(b"\n".join(ordered) + b"\n").hexdigest() == REFERENCES[threshold],
            f"{path}: different raw dataset version")
    counts = Counter()
    sample_ids = []
    for record in ordered:
        key = sha256(record).hexdigest()
        counts[key] += 1
        sample_ids.append(f"{key}-{counts[key]}")
    source = split.sort_values("Row_Index")
    hashes = [sha256(seq.encode("utf-8")).hexdigest() for seq in raw.Sequence]
    for expected, actual in ((sample_ids, source.Sample_ID), (hashes, source.Sequence_SHA256),
                             (raw.Species, source.Species), (raw.Accession, source.Accession)):
        require(np.array_equal(expected, actual), f"{path}: split does not identify the raw rows")
    # Input order, reference fingerprint and row membership are all checked here.
    train, test = train_test_split(raw.index.to_numpy(), test_size=0.2,
                                   stratify=source.Species_Label.to_numpy(), random_state=42)
    for partition, indices in (("train", train), ("test", test)):
        published = split.loc[split.Partition == partition].sort_values("Split_Position")
        require(np.array_equal(indices, published.Row_Index),
                f"{path}: reproduced split differs from saved rows")
    return raw


def sequence_similarity(raw, split, test):
    """Screen same-length pairs involving test rows, using at most two substitutions."""
    upper = raw.Sequence.str.upper()
    signature = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")
    canonical = [min(s, s.translate(signature)[::-1]) for s in upper]
    # Forward/reverse exact matches are counted independently of the Hamming screen.
    train_set = set(split.loc[split.Partition == "train", "Row_Index"])
    test_set = set(test.Row_Index)
    reverse_overlap = len({canonical[i] for i in test_set} & {canonical[i] for i in train_set})
    reverse_within = len(test_set) - len({canonical[i] for i in test_set})
    bins = defaultdict(list)
    for i, sequence in enumerate(upper):
        bins[len(sequence)].append(i)
    species = raw.Species.to_numpy()
    parent = {i: i for i in test_set}

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    counts = Counter()
    across_test_rows = set()
    for length, indices in bins.items():
        train = np.array([i for i in indices if i in train_set], dtype=int)
        heldout = [i for i in indices if i in test_set]
        if not heldout:
            continue
        ordered = np.r_[train, np.asarray(heldout, dtype=int)]
        codes = np.frombuffer("".join(upper.iloc[ordered]).encode("ascii"),
                              dtype=np.uint8).reshape(-1, length)
        for j, i in enumerate(heldout, start=len(train)):
            neighbors = np.flatnonzero(np.count_nonzero(codes[:j] != codes[j], axis=1) <= 2)
            for k in ordered[neighbors]:
                different = species[i] != species[k]
                if k in train_set:
                    counts["near_train_test_pairs"] += 1
                    counts["near_train_test_cross_species_pairs"] += different
                    across_test_rows.add(i)
                else:
                    counts["near_test_test_pairs"] += 1
                    counts["near_test_test_cross_species_pairs"] += different
                    if not different:
                        parent[root(k)] = root(i)
    clusters = np.array([root(i) for i in test.Row_Index])
    result = {field: counts[field] for field in (
        "near_train_test_pairs", "near_train_test_cross_species_pairs",
        "near_test_test_pairs", "near_test_test_cross_species_pairs")}
    result.update(near_train_test_affected_test_rows=len(across_test_rows),
                  near_test_clusters=len(set(clusters)),
                  near_test_non_singleton_clusters=sum(n > 1 for n in Counter(clusters).values()),
                  test_reverse_complement_duplicate_rows=reverse_within,
                  train_test_reverse_complement_shared_hashes=reverse_overlap)
    return result, clusters


def verify_dnabert(root, heldout, cv, data_dir=None):
    run = root / DNABERT
    manifest = pd.read_csv(run / "dnabert_s_dataset_manifest.csv")
    distributions = pd.read_csv(run / "dnabert_s_training_class_distributions.csv")
    cv_folds = pd.read_csv(run / "dnabert_s_cv_fold_metrics.csv")
    cv_winners = rows_by_experiment(pd.read_csv(run / "dnabert_s_cv_selected_results.csv"))
    checks, predictions, cluster_ids = {}, {}, {}
    for item in manifest.itertuples(index=False):
        t = item.Threshold
        stem = f"dnabert_s_threshold{t}"
        split = pd.read_csv(run / f"{stem}_split_indices.csv")
        inner = pd.read_csv(run / f"{stem}_inner_cv_indices.csv")
        mapping = pd.read_csv(run / f"{stem}_class_labels.csv")
        classes = np.arange(item.Species)
        require(item.Dataset_SHA256 == REFERENCES[t]
                and np.array_equal(mapping.Species_Label, classes)
                and list(mapping.Species) == sorted(set(split.Species)),
                f"{stem}: unexpected dataset or class mapping")
        require(np.array_equal(mapping.Species.to_numpy()[split.Species_Label], split.Species)
                and split.Dataset_SHA256.eq(REFERENCES[t]).all()
                and set(split.Partition) == {"train", "test"}
                and len(split) == item.Samples
                and np.array_equal(np.sort(split.Row_Index), np.arange(item.Samples)),
                f"{stem}: invalid split rows")
        identity_join(split, split, IDENTIFIERS)
        for key in ("Accession", "Sequence_SHA256"):
            require(split[key].notna().all() and split[key].is_unique,
                    f"{stem}: ambiguous {key} for row-wise resampling")
        train = split.loc[split.Partition == "train"].sort_values("Split_Position")
        test = split.loc[split.Partition == "test"].sort_values("Sample_ID")
        for side, n in ((train, item.Training_Samples), (test, item.Test_Samples)):
            require(np.array_equal(np.sort(side.Split_Position), np.arange(n))
                    and np.array_equal(np.unique(side.Species_Label), classes),
                    f"{stem}: partition size or class coverage differs")
        require(test.CV_Validation_Fold.isna().all() and
                set(inner.CV_Fold) == set(range(1, item.CV_Folds + 1))
                and set(inner.Partition) == {"fit", "validation"}
                and len(inner) == item.CV_Folds * len(train),
                f"{stem}: unexpected CV assignments")
        fit_rows = {0: train}
        for fold in range(1, item.CV_Folds + 1):
            for partition, expected in (("fit", train.loc[train.CV_Validation_Fold != fold]),
                                        ("validation", train.loc[train.CV_Validation_Fold == fold])):
                saved = inner.loc[(inner.CV_Fold == fold) & (inner.Partition == partition)]
                identity_join(expected, saved, (*IDENTIFIERS, "Dataset_SHA256"))
                require(np.array_equal(np.unique(saved.Species_Label), classes),
                        f"{stem}: {partition} fold {fold} missing species")
                if partition == "fit":
                    fit_rows[fold] = saved
        raw = verify_raw(root, item, split, data_dir)
        truth = test.Species_Label.to_numpy()
        info = {
            "dataset_sha256": REFERENCES[t], "n_reference_train": len(train),
            "n_reference_test": len(test), "classes": item.Species,
            "test_singleton_species": int(np.count_nonzero(np.bincount(truth) == 1)),
            "duplicate_reference_sample_ids": 0, "duplicate_reference_accessions": 0,
            "duplicate_reference_exact_hashes": 0, "train_test_exact_hash_overlap": 0,
            "raw_reference_and_split_verified": raw is not None,
            "near_sequence_screen": "completed" if raw is not None else "raw reference unavailable",
        }
        if raw is not None:
            similarity, cluster_ids[t] = sequence_similarity(raw, split, test)
            info.update(similarity)
        checks[t] = (info, set(split.Sample_ID), set(test.Sample_ID))
        for sampling in SAMPLING:
            name = experiment(t, sampling)
            directory = run / "experiments" / name
            completed = read_json(directory / "completed.json")
            for artifact, checksum in completed["artifacts"].items():
                require(sha256((directory / artifact).read_bytes()).hexdigest() == checksum,
                        f"{name}: invalid checksum for {artifact}")
            config = read_json(directory / "experiment_configuration.json")
            contract = {k: config[k] for k in
                        ("run", "experiment", "dataset_sha256", "embedding_sha256", "embedding_dim")}
            require(config["dataset_sha256"] == REFERENCES[t]
                    and config["experiment"]["Experiment"] == name
                    and config["run"].startswith(run.name)
                    and sha256(json.dumps(contract, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False).encode("utf-8")).hexdigest()
                    == completed["signature"], f"{name}: mismatched experiment configuration")
            pred = pd.read_csv(directory / "heldout_predictions.csv").rename(columns={
                "True_Species": "Species", "True_Label": "Species_Label"})
            aligned = identity_join(test, pred, (*IDENTIFIERS, "Dataset_SHA256", "Split_Position"))
            y_pred = aligned.Predicted_Label.to_numpy()
            require(np.isin(y_pred, classes).all() and np.array_equal(
                mapping.Species.to_numpy()[y_pred], aligned.Predicted_Species)
                and np.array_equal(truth == y_pred, aligned.Correct),
                f"{name}: invalid prediction encoding")
            probabilities = pd.read_csv(directory / "heldout_probabilities.csv")
            columns = mapping.Probability_Column.tolist()
            require(probabilities.columns.tolist() == ["Split_Position", "Row_Index", "Sample_ID",
                                                         *columns], f"{name}: invalid probability mapping")
            scores = identity_join(test, probabilities, ("Row_Index", "Split_Position"))[columns].to_numpy()
            require(np.isfinite(scores).all() and (scores >= 0).all()
                    and np.allclose(scores.sum(axis=1), 1, atol=1e-6, rtol=0)
                    and np.array_equal(scores.argmax(axis=1), y_pred)
                    and np.allclose(scores.max(axis=1), aligned.Confidence),
                    f"{name}: invalid probability values")
            final = heldout.loc[(heldout.dataset == f"Min{t}") & (heldout.model == "DNABERT-S")
                                & (heldout.sampling == sampling)].iloc[0]
            bundle = read_json(directory / "result.json")
            calculated = calculate_metrics(truth, y_pred, scores, classes)
            for metric in METRICS:
                require(np.isclose(calculated[metric], final[metric], atol=1e-8, rtol=0.0)
                        and np.isclose(bundle[metric], final[metric], atol=1e-12, rtol=0.0),
                        f"{name}: {metric} does not reproduce")
            winner = cv_winners[name]
            scores_cv = cv_folds.loc[(cv_folds.Experiment == name)
                                     & (cv_folds.Candidate == winner["Candidate"])
                                     & (cv_folds.Epochs == winner["Epochs"])]
            require(len(scores_cv) == item.CV_Folds
                    and np.allclose(scores_cv[list(METRICS)].mean(),
                                    [winner[f"{m}_mean"] for m in METRICS])
                    and np.allclose(scores_cv[list(METRICS)].std(ddof=1),
                                    [winner[f"{m}_std"] for m in METRICS]),
                    f"{name}: selected CV scores do not reproduce")
            published_cv = cv.loc[(cv.dataset == f"Min{t}") & (cv.model == "DNABERT-S")
                                  & (cv.sampling == sampling)]
            require(len(published_cv) == 1 and published_cv.cv_folds.iloc[0] == item.CV_Folds,
                    f"{name}: incorrect consolidated fold count")
            for fold, fitting in fit_rows.items():
                rows = distributions.loc[(distributions.Experiment == name)
                                         & (distributions.Fold == fold)
                                         & (distributions.Stage == ("Final" if fold == 0 else "CV"))]
                rows = rows.sort_values("Species_Label")
                before = np.bincount(fitting.Species_Label, minlength=len(classes))
                after = before if sampling == "Original" else np.maximum(before, 30)
                require(np.array_equal(rows.Species_Label, classes)
                        and np.array_equal(rows.Species, mapping.Species)
                        and np.array_equal(rows.Train_Before, before)
                        and np.array_equal(rows.Train_After, after)
                        and (fold != 0 or sum(after) == bundle["Resampled_Training_Samples"]),
                        f"{name}: fold {fold} does not reconcile with the training-only class audit")
            predictions[t, sampling] = (truth, y_pred)
    require(set(checks) == set(THRESHOLDS), "DNABERT-S manifest thresholds are incomplete")
    require(checks[10][1] <= checks[5][1], "Min10 is not an identifier subset of Min5")
    for info, _, _ in checks.values():
        info["min5_min10_test_ids_in_common"] = len(checks[5][2] & checks[10][2])
    return {t: info for t, (info, _, _) in checks.items()}, predictions, cluster_ids


def calculate_metrics(truth, predictions, scores, labels):
    def macro(metric):
        return metric(truth, predictions, labels=labels, average="macro", zero_division=0)

    return {
        "Accuracy": metrics.accuracy_score(truth, predictions),
        "Precision_macro": macro(metrics.precision_score),
        "Recall_macro": macro(metrics.recall_score),
        "F1_macro": macro(metrics.f1_score),
        "Balanced_Accuracy": metrics.balanced_accuracy_score(truth, predictions),
        "MCC": metrics.matthews_corrcoef(truth, predictions),
        "AUC_macro": metrics.roc_auc_score(truth, scores, labels=labels, multi_class="ovr",
                                           average="macro"),
    }
