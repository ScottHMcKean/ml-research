"""Bundle structure checks: no workspace needed."""

from pathlib import Path

import pytest
import yaml

from trade_risk.promotion import APPROVAL_TASK

ROOT = Path(__file__).resolve().parent.parent


def _load(path):
    return yaml.safe_load((ROOT / path).read_text())


@pytest.fixture(scope="module")
def jobs():
    out = {}
    for f in sorted((ROOT / "resources").glob("*.yml")):
        out.update(yaml.safe_load(f.read_text())["resources"]["jobs"])
    return out


def test_every_notebook_path_exists(jobs):
    for name, job in jobs.items():
        for task in job["tasks"]:
            rel = task["notebook_task"]["notebook_path"]
            assert (ROOT / "resources" / rel).resolve().exists(), f"{name}.{task['task_key']}: {rel}"


def test_deployment_job_follows_the_mlflow_contract(jobs):
    job = jobs["trade_risk_deployment"]
    # Deployment jobs need exactly these two job-level parameters.
    assert [p["name"] for p in job["parameters"]] == ["model_name", "model_version"]
    assert job["max_concurrent_runs"] == 1
    tasks = {t["task_key"]: t for t in job["tasks"]}
    assert list(tasks) == ["evaluation", APPROVAL_TASK, "deployment"]
    assert tasks[APPROVAL_TASK]["max_retries"] == 0
    assert tasks[APPROVAL_TASK]["disable_auto_optimization"] is True  # serverless auto-retry off
    assert tasks["deployment"]["depends_on"] == [{"task_key": APPROVAL_TASK}]


def test_training_links_the_deployment_job(jobs):
    params = {p["name"]: p["default"] for p in jobs["trade_risk_training"]["parameters"]}
    assert params["deployment_job_id"] == "${resources.jobs.trade_risk_deployment.id}"


def test_every_job_alerts_on_failure(jobs):
    for name, job in jobs.items():
        assert job["email_notifications"]["on_failure"], name


def test_environments_and_service_principal():
    targets = _load("databricks.yml")["targets"]
    assert {"dev", "stg", "prod"} <= set(targets)
    assert targets["dev"]["mode"] == "development"
    for t in ("stg", "prod"):
        assert targets[t]["mode"] == "production"
        assert targets[t]["run_as"]["service_principal_name"] == "${var.service_principal}"
    assert targets["prod"]["variables"]["scale_to_zero"] == "false"


def test_runtime_requirements_are_exact_pins():
    for f in ("requirements.txt", "requirements-dev.txt"):
        for line in (ROOT / f).read_text().splitlines():
            line = line.split("#")[0].strip()
            if line:
                assert "==" in line and ">" not in line and "<" not in line, f"{f}: {line}"
