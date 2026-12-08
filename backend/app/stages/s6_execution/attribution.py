"""Identify the smallest suspect step and reuse verified upstream results on retry."""
from __future__ import annotations

from ...schemas.execution import FailureAttribution, VerificationReport

MAX_STEP_RETRIES = 2


def attribute(
    *, step_order: list[str], report: VerificationReport, step_failures: dict[str, int], has_fallback_asset: bool,
) -> FailureAttribution:
    failed = [c for c in report.checks if not c.passed and c.step_id]
    # Repair the earliest step implicated by a failed check.
    failed.sort(key=lambda c: step_order.index(c.step_id) if c.step_id in step_order else 10**6)
    first = failed[0]
    suspect = first.step_id
    retained = step_order[: step_order.index(suspect)] if suspect in step_order else []

    if first.name == "schema_match":
        # Retrying cannot add missing fields to a source.
        action = "switch_asset" if has_fallback_asset else "give_up"
    elif step_failures.get(suspect, 0) >= MAX_STEP_RETRIES:
        action = "switch_asset" if has_fallback_asset else "give_up"
    else:
        action = "retry_step"
    return FailureAttribution(
        suspect_step=suspect, reason=f"{first.name}: {first.detail}", rollback_to=suspect,
        retained_steps=[] if action == "switch_asset" else retained, next_action=action,
    )
