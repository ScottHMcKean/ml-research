from trade_risk.promotion import APPROVAL_TASK, decide, is_approved


def test_first_model_promotes_when_above_floor():
    d = decide({"test_auprc": 0.4}, None, min_value=0.3)
    assert d.promote and "no champion" in d.reason


def test_below_floor_is_rejected():
    assert not decide({"test_auprc": 0.2}, None, min_value=0.3).promote


def test_regression_beyond_tolerance_is_rejected():
    d = decide({"test_auprc": 0.40}, {"test_auprc": 0.46}, max_regression=0.01)
    assert not d.promote and "worse than champion" in d.reason


def test_small_regression_within_tolerance_promotes():
    assert decide({"test_auprc": 0.455}, {"test_auprc": 0.46}, max_regression=0.01).promote


def test_missing_metric_is_rejected():
    assert not decide({"test_auc": 0.7}, None).promote


def test_approval_tag_name_follows_deployment_job_rule():
    assert APPROVAL_TASK.lower().startswith("approval")


def test_approval_needs_the_exact_tag():
    assert is_approved({APPROVAL_TASK: "Approved"})
    assert is_approved({APPROVAL_TASK: " approved "})
    assert not is_approved({APPROVAL_TASK: "Rejected"})
    assert not is_approved({})
