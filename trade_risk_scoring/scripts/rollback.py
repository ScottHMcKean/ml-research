"""Roll back the trade-risk model in two steps, with no retraining.

1. Move the `champion` alias to an earlier version.
2. Point the serving endpoint at that version.

The default target is the version in the current champion's `previous_champion`
tag, which 06_deploy writes. Examples:

    python3 scripts/rollback.py --profile <profile> --model <catalog>.<schema>.trade_risk_xgboost \
        --endpoint trade_risk_scorer
    python3 scripts/rollback.py --profile <profile> --model ... --endpoint ... --version 5

Needs: databricks-sdk and mlflow-skinny (requirements-dev.txt).
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", help="Databricks CLI profile (or use DATABRICKS_* env vars)")
    ap.add_argument("--model", required=True, help="<catalog>.<schema>.<model>")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--version", help="version to restore (default: previous_champion tag)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.profile:
        os.environ["DATABRICKS_CONFIG_PROFILE"] = a.profile
    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import ServedEntityInput

    mlflow.set_tracking_uri("databricks")
    client = mlflow.MlflowClient(registry_uri="databricks-uc")
    current = client.get_model_version_by_alias(a.model, "champion")
    target = a.version or current.tags.get("previous_champion")
    if not target:
        raise SystemExit(f"v{current.version} has no previous_champion tag; pass --version")
    if str(target) == str(current.version):
        raise SystemExit(f"v{target} is already the champion")
    client.get_model_version(a.model, str(target))  # fails if the version does not exist

    w = WorkspaceClient(profile=a.profile) if a.profile else WorkspaceClient()
    entity = w.serving_endpoints.get(a.endpoint).config.served_entities[0]
    print(f"champion v{current.version} -> v{target}; endpoint {a.endpoint} -> v{target}")
    if a.dry_run:
        return
    client.set_registered_model_alias(a.model, "champion", str(target))
    client.set_model_version_tag(a.model, str(target), "rolled_back_from", str(current.version))
    w.serving_endpoints.update_config_and_wait(
        name=a.endpoint,
        served_entities=[ServedEntityInput(
            entity_name=a.model,
            entity_version=str(target),
            workload_size=entity.workload_size,
            scale_to_zero_enabled=entity.scale_to_zero_enabled,
        )],
    )
    print("done")


if __name__ == "__main__":
    main()
