from eval.run_eval import run


def test_eval_harness_measures_contract():
    results, metrics = run(real=False)
    assert metrics["cases"] == len(results) == 13
    # No-evidence questions must be refused, every time.
    assert metrics["refusal_accuracy"] == 1.0
    # Answerable questions must retrieve the right runbook.
    assert metrics["retrieval_hit_rate"] >= 0.85
    assert metrics["false_refusal_rate"] == 0.0
