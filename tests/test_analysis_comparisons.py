"""Check seed pairing, model ranking and early-stopped training histories."""

import csv
import json
from statistics import stdev

import pytest

from analysis_comparisons import _pooling_analysis, paired_ablations, paired_metric, svm_rankings, training_dynamics


def test_metric_pairs_by_seed_and_uses_sample_standard_deviation():
    baseline = {17: 0.25, 42: 0.875, 73: 0.50}
    ablated = {73: 0.50, 17: 0.75, 42: 0.625}
    result = paired_metric(baseline, ablated)
    assert result["wins"] == result["losses"] == result["ties"] == 1
    assert result["by_seed"]["42"] == {"baseline": 0.875, "ablated": 0.625, "delta": -0.25}
    assert result["baseline"]["std"] == pytest.approx(stdev(baseline.values()))
    assert result["ablated"]["std"] == pytest.approx(stdev(ablated.values()))
    assert result["paired_delta"]["mean"] == pytest.approx((0.5 - 0.25) / 3)
    assert result["paired_delta"]["std"] == pytest.approx(stdev([0.5, -0.25, 0.0]))


@pytest.mark.parametrize("base,variant", [({}, {}), ({17: 0.5}, {42: 0.5})])
def test_metric_refuses_empty_or_unmatched_pairs(base, variant):
    with pytest.raises(ValueError):
        paired_metric(base, variant)


def lstm_run(directory, seed, history, best_epoch, best_dev, test_f1):
    run_path = directory / str(seed)
    run_path.mkdir()
    with (run_path / "lstm_history.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_loss", "dev_macro_f1"))
        writer.writerows(history)
    manifest = {"dataset": "ravdess", "target": "speech", "seed": seed, "models": ["lstm"],
                "epochs": 25, "pooling": "mean", "grad_clip": 1.0}
    metrics = {"lstm": {"best_epoch": best_epoch, "best_dev_macro_f1": best_dev, "macro_f1": test_f1}}
    return run_path, manifest, metrics


def test_training_epochs_use_only_seeds_still_training(tmp_path):
    runs = {
        17: lstm_run(tmp_path, 17, [(1, 2.0, 0.4), (2, 1.4, 0.8), (3, 1.0, 0.5)], 2, 0.8, 0.55),
        42: lstm_run(tmp_path, 42, [(1, 1.2, 0.5), (2, 1.0, 0.4)], 1, 0.5, 0.75),
    }
    result = training_dynamics({"benchmark": {"ravdess/speech": runs}})
    model = result["variants"]["benchmark"]["ravdess/speech"]["lstm"]
    epochs = model["epochs"]
    assert [(row["epoch"], row["n"]) for row in epochs] == [(1, 2), (2, 2), (3, 1)]
    assert epochs[0]["train_loss"]["mean"] == pytest.approx(1.6)
    assert epochs[1]["dev_macro_f1"]["mean"] == pytest.approx(0.6)
    assert epochs[2]["dev_macro_f1"]["mean"] == pytest.approx(0.5)
    assert model["best_epoch_counts"] == {"1": 1, "2": 1}
    assert model["per_seed"]["17"]["epochs_run"] == 3
    assert model["per_seed"]["17"]["dev_minus_test_macro_f1"] == pytest.approx(0.25)
    assert model["dev_minus_test_macro_f1"]["mean"] == pytest.approx(0.0)


@pytest.mark.parametrize("history,best_epoch,best_dev", [
    ([(1, 1.0, 0.7), (3, 0.5, 0.6)], 1, 0.7),
    ([(1, 1.0, 0.7), (2, 0.5, 0.6)], 2, 0.6),
    ([(1, 1.0, 0.7), (2, 0.5, 0.6)], 1, 0.9),
])
def test_training_dynamics_refuses_history_metric_inconsistencies(tmp_path, history, best_epoch, best_dev):
    run = lstm_run(tmp_path, 17, history, best_epoch, best_dev, 0.5)
    with pytest.raises(ValueError):
        training_dynamics({"benchmark": {"ravdess/speech": {17: run}}})


def test_svm_ranking_replaces_only_svm_and_ranks_the_seed_means(tmp_path):
    def make_run(seed, scores):
        manifest = {"models": list(scores), "seed": seed, "svm_info": {"svm_best_c": 1.0}}
        return tmp_path, manifest, {name: {"macro_f1": f1} for name, f1 in scores.items()}

    benchmark = {
        17: make_run(17, {"svm": 0.5, "cnn": 0.7, "lstm": 0.4, "transformer": 0.3}),
        42: make_run(42, {"svm": 0.5, "cnn": 0.7, "lstm": 0.6, "transformer": 0.3}),
    }
    tuned = {42: make_run(42, {"svm": 0.45}), 17: make_run(17, {"svm": 1.0})}
    result = svm_rankings(benchmark, tuned)
    seed_42 = result["per_seed"]["42"]
    assert seed_42["svm_rank_changed"] is False
    assert seed_42["fixed_c"]["svm"]["rank"] == seed_42["tuned_c"]["svm"]["rank"] == 3
    assert result["per_seed"]["17"]["svm_rank_changed"] is True
    overall = result["across_seeds"]
    assert overall["svm_rank_changed"] is True
    assert overall["tuned_c"]["svm"]["rank"] == 1
    assert overall["tuned_c"]["svm"]["macro_f1"] == pytest.approx(0.725)
    assert overall["tuned_c"]["cnn"]["macro_f1"] == overall["fixed_c"]["cnn"]["macro_f1"]


def test_pooling_interaction_is_a_within_seed_difference_of_clipping_effects(tmp_path):
    task = "ravdess/speech"
    scores = {
        "benchmark": {17: 0.7, 42: 0.6},  # mean, clipped
        "bilstm_pooling/mean_noclip": {42: 0.2, 17: 0.5},
        "bilstm_pooling/last_clip": {17: 0.6, 42: 0.5},
        "bilstm_pooling/last_noclip": {42: 0.4, 17: 0.2},
        "bilstm_pooling/mean_max": {17: 0.8, 42: 0.7},
    }
    index = {}
    for variant, seed_scores in scores.items():
        runs = {}
        for seed, value in seed_scores.items():
            directory = tmp_path / variant / str(seed)
            directory.mkdir(parents=True)
            (directory / "lstm_predictions.csv").write_text(
                "sample,true,predicted\na,happy,sad\nb,sad,sad\n", encoding="utf-8-sig")
            metrics = dict.fromkeys(("accuracy", "macro_f1", "weighted_f1"), value)
            runs[seed] = (directory, {"classes": ["happy", "sad"]}, {"lstm": metrics})
        index[variant] = {task: runs}
    result = _pooling_analysis(index)["factorial"][task]
    interaction = result["effects"]["macro_f1"]["clipping_by_pooling_interaction"]
    assert interaction["by_seed"]["17"]["delta"] == pytest.approx(-0.2)
    assert interaction["by_seed"]["42"]["delta"] == pytest.approx(0.3)
    assert interaction["paired_delta"]["mean"] == pytest.approx(0.05)
    assert interaction["wins"] == interaction["losses"] == 1
    assert result["test_prediction_concentration"]["last_noclip"]["42"]["most_predicted_share"] == 1.0


def test_paired_ablations_links_artifacts_diagnostics_and_selected_c(tmp_path, monkeypatch):
    meld, eeg = "meld/utterance", "deap/arousal"

    def seed_runs(variant, task, scores, *, fear_recalls=None, selected_c=None):
        runs = {}
        for i, seed in enumerate((17, 42)):
            directory = tmp_path / variant / task / str(seed)
            directory.mkdir(parents=True)
            metrics = dict.fromkeys(("macro_f1", "accuracy", "weighted_f1"), scores[i])
            classes = ["fear", "neutral"] if task == meld else ["low", "high"]
            manifest = {"classes": classes, "svm_info": {
                "svm_best_c": selected_c[i] if selected_c else 1.0,
                "svm_dev_macro_f1": 0.6 if selected_c else None,
            }}
            if fear_recalls:
                report = {"fear": {"recall": fear_recalls[i]}, "neutral": {"recall": 0.75}}
                (directory / "svm_classification.json").write_text(json.dumps(report), encoding="utf-8-sig")
            runs[seed] = directory, manifest, {"svm": metrics}
        return runs

    index = {
        "benchmark": {meld: seed_runs("benchmark", meld, [0.4, 0.5], fear_recalls=[0.5, 0.75]),
                      eeg: seed_runs("benchmark", eeg, [0.5, 0.6])},
        "unweighted": {meld: seed_runs("unweighted", meld, [0.45, 0.55], fear_recalls=[0.25, 0.25])},
        "meld_context": {meld: seed_runs("meld_context", meld, [0.5, 0.55])},
        "eeg_baseline": {eeg: seed_runs("eeg_baseline", eeg, [0.75, 0.55])},
        "svm_tune": {meld: seed_runs("svm_tune", meld, [0.4, 0.55], selected_c=[1.0, 0.1])},
    }
    def subset(c0, c2):
        rows = {
            str(seed): {"context_0": {"accuracy": base, "macro_f1": base},
                        "context_2": {"accuracy": ablated, "macro_f1": ablated}}
            for seed, base, ablated in zip((17, 42), c0, c2)
        }
        return {"models": {"svm": {"per_seed": rows}}}

    diagnostics = {"hey": subset([0.5, 0.75], [0.25, 0.5]),
                   "short_utterances": subset([0.3, 0.4], [0.6, 0.4])}
    monkeypatch.setattr("analysis_comparisons._pooling_analysis", lambda _: {"factorial": {}})
    studies = paired_ablations(index, diagnostics)
    assert set(studies) == {"unweighted", "meld_context", "bilstm_pooling", "eeg_baseline", "svm_tune"}
    fear = studies["unweighted"]["tasks"][meld]["svm"]["per_class_recall"]["fear"]
    assert fear["paired_delta"]["mean"] == pytest.approx(-0.375)
    context = studies["meld_context"]["tasks"][meld]["svm"]
    assert context["hey"]["accuracy"]["losses"] == 2
    assert context["short_utterances"]["macro_f1"]["by_seed"]["42"]["delta"] == 0
    eeg_scores = studies["eeg_baseline"]["tasks"][eeg]["svm"]["macro_f1"]
    assert eeg_scores["paired_delta"]["mean"] == pytest.approx(0.1)
    selections = studies["svm_tune"]["tasks"][meld]["svm"]["regularization_by_seed"]
    assert selections["17"]["selected_c"] == 1.0
    assert selections["42"] == {"fixed_c": 1.0, "selected_c": 0.1, "selected_dev_macro_f1": 0.6}
