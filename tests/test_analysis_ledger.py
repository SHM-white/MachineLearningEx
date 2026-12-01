import csv
import json
import shutil

import pytest

from analysis_ledger import LEDGER_NAME, build_ledger


def example(root):
    directory = root / "meld" / "utterance" / "svm-weighted-42"
    directory.mkdir(parents=True)
    run = {"dataset": "meld", "target": "utterance", "models": ["svm"], "seed": 42,
           "device": "cpu", "class_weighting": True, "sizes": {"train": 3, "dev": 1, "test": 1}}
    metrics = {"svm": {"accuracy": 1, "macro_f1": 0.5, "weighted_f1": 1}}
    (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
    (directory / "splits.csv").write_text("split,sample\ntrain,t\ndev,d\ntest,e\n", encoding="utf-8")
    (directory / "metrics.csv").write_text("model,accuracy,macro_f1,weighted_f1\nsvm,1,0.5,1\n",
                                            encoding="utf-8")
    return directory, run, metrics


def test_original_legacy_link_is_preserved_and_hardware_check_stays_separate(tmp_path):
    root = tmp_path / "results"
    directory, run, _ = example(root)
    alias = directory.with_name("seed-42-archive")
    shutil.copytree(directory, alias)
    hardware = root / "硬件验证" / "seed-42"
    shutil.copytree(directory, hardware)
    (hardware / "run.json").write_text(json.dumps(dict(run, threads=2)), encoding="utf-8")
    old_path = directory.relative_to(tmp_path).as_posix()
    (root / LEDGER_NAME).write_text("结果目录\n" + old_path + "\n", encoding="utf-8-sig")
    fields, rows = build_ledger(root, {}, {})
    assert len(rows) == 2
    original = next(r for r in rows if r["实验配置"] == "historical")
    assert original["实验分组"] == "legacy"
    assert original["结果目录"] == old_path
    assert original["存档副本目录"] == alias.relative_to(tmp_path).as_posix()
    assert original["宏平均F1"] == "0.5"
    assert original["池化"] is None
    assert {r["实验配置"] for r in rows} == {"historical", "hardware_check"}
    with (root / LEDGER_NAME).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    assert build_ledger(root, {}, {}) == (fields, rows)


def test_distinct_stages_config_and_per_model_device(tmp_path):
    root = tmp_path / "results"
    _, old_run, metrics = example(root)
    run = dict(old_run, models=["svm", "cnn"], device="xpu", requested_device="xpu",
               model_devices={"cnn": "xpu", "svm": "cpu"}, device_name="Intel Arc",
               pooling="mean", grad_clip=1, context_window=0, svm_tune=False,
               model_params={"cnn": 22, "svm": None}, svm_info={"svm_best_c": 1})
    metrics["cnn"] = dict(metrics["svm"], elapsed_seconds=10, best_epoch=3)
    baseline = root / "benchmark" / "meld" / "utterance" / "seed-42"
    ablated = root / "ablations" / "svm_tune" / "meld" / "utterance" / "seed-42"
    timing = root / "timing" / "xpu" / "meld" / "utterance" / "seed-42"
    def task(source, manifest, scores):
        return {"meld/utterance": {42: (source, manifest, scores)}}

    index = {"benchmark": task(baseline, run, metrics),
             "svm_tune": task(ablated, dict(run, svm_tune=True, svm_info={"svm_best_c": 0.1}),
                              {"svm": metrics["svm"]})}
    fields, rows = build_ledger(root, index, {"xpu": task(timing, run, {"cnn": metrics["cnn"]})})
    assert all(set(row) == set(fields) for row in rows)
    assert [r["实验分组"] for r in rows] == ["benchmark", "benchmark", "ablations", "timing", "legacy"]
    cnn, svm, tuned, timed, _ = rows
    assert (cnn["实际设备"], cnn["设备名称"], cnn["参数量"], cnn["耗时秒"]) == ("xpu", "Intel Arc", 22, 10)
    assert (svm["实际设备"], svm["设备名称"]) == ("cpu", None)
    assert (tuned["实验配置"], tuned["SVM调参"], tuned["SVM选定C"]) == ("svm_tune", True, 0.1)
    assert timed["实验配置"] == "xpu"
    with pytest.raises(ValueError, match="Duplicate source"):
        build_ledger(root, index, {"xpu": task(baseline, run, metrics)})


def test_interrupted_legacy_run_only_contributes_published_models(tmp_path):
    root = tmp_path / "results"
    directory, run, _ = example(root)
    (directory / "run.json").write_text(json.dumps(dict(run, models=["svm", "lstm"])), encoding="utf-8")
    _, rows = build_ledger(root, {}, {})
    assert [(r["实验分组"], r["模型"]) for r in rows] == [("legacy", "svm")]
