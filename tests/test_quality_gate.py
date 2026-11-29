import math

from ml_pipeline.evaluate_rag import check_gate

GOOD = {
    "faithfulness": 0.93,
    "context_recall": 0.87,
    "refusal_accuracy": 1.0,
    "answer_rate": 0.83,
    "rbac_leaks": [],
}


def test_good_run_passes():
    assert check_gate(dict(GOOD)) == []


def test_unscored_metric_fails_the_gate():
    for metric in ("faithfulness", "context_recall"):
        failures = check_gate({**GOOD, metric: math.nan})
        assert any(f.startswith(f"{metric} could not be scored") for f in failures)
    assert check_gate({k: v for k, v in GOOD.items() if k != "faithfulness"})


def test_provider_failure_that_refuses_everything_fails_the_gate():
    failures = check_gate({**GOOD, "answer_rate": 0.222})
    assert failures == ["answer_rate 0.222 < 0.60"]


def test_access_leak_fails_the_gate():
    assert check_gate({**GOOD, "rbac_leaks": [{"case": "x"}]}) == ["1 access-control leak(s)"]
