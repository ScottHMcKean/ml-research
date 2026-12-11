"""Promotion rules for the deployment job.

The evaluation task scores the challenger (the new model version) and the current
champion on the same held-out data. It then calls `decide`. The approval task calls
`is_approved`. Both functions are pure, so unit tests cover them.
"""

from __future__ import annotations

from dataclasses import dataclass

APPROVAL_TASK = "Approval_Check"  # MLflow deployment jobs: task name starts with "approval"
APPROVED = "Approved"


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str


def decide(
    challenger: dict[str, float],
    champion: dict[str, float] | None,
    *,
    metric: str = "test_auprc",
    min_value: float = 0.0,
    max_regression: float = 0.0,
) -> Decision:
    """Return whether the challenger may go to approval.

    The challenger must reach `min_value` on `metric`. If a champion exists, the
    challenger must not be worse than the champion by more than `max_regression`.
    """
    if metric not in challenger:
        return Decision(False, f"challenger has no '{metric}' metric")
    value = challenger[metric]
    if value < min_value:
        return Decision(False, f"challenger {metric}={value:.4f} is below the floor {min_value:.4f}")
    if not champion or metric not in champion:
        return Decision(True, f"no champion to compare; challenger {metric}={value:.4f}")
    base = champion[metric]
    if value < base - max_regression:
        return Decision(
            False,
            f"challenger {metric}={value:.4f} is worse than champion {base:.4f} "
            f"by more than {max_regression:.4f}",
        )
    return Decision(True, f"challenger {metric}={value:.4f} vs champion {base:.4f}")


def is_approved(tags: dict[str, str], key: str = APPROVAL_TASK) -> bool:
    """True when a reviewer set the approval tag on the model version."""
    return str(tags.get(key, "")).strip().lower() == APPROVED.lower()
