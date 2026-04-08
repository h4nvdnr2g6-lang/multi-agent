"""Deterministic graders for the multi-agent strategy tasks."""

from __future__ import annotations

import math
from typing import Dict

from .tasks import TaskSpec


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def grade_episode(task: TaskSpec, summary: Dict[str, float]) -> Dict[str, float]:
    margin = float(summary.get("final_margin", 0.0))
    adaptation_hits = float(summary.get("adaptation_hits", 0.0))
    rule_changes = float(summary.get("rule_changes", 1.0))
    info_gain = float(summary.get("info_gain", 0.0))
    invalid_actions = float(summary.get("invalid_actions", 0.0))
    turns_used = float(summary.get("turns_used", task.max_turns))

    outcome_score = _sigmoid((margin - task.target_margin / 2.0) / max(1.0, task.target_margin / 3.0))
    adaptation_score = _clamp01(adaptation_hits / max(1.0, rule_changes))
    info_score = _clamp01(info_gain / max(1.0, task.max_turns * 0.85))
    stability_score = _clamp01(1.0 - invalid_actions / max(1.0, task.max_turns))
    efficiency_score = _clamp01(1.0 - max(0.0, turns_used - task.max_turns * 0.6) / max(1.0, task.max_turns * 0.6))

    weights = {
        "easy": (0.40, 0.20, 0.15, 0.15, 0.10),
        "medium": (0.45, 0.25, 0.15, 0.10, 0.05),
        "hard": (0.50, 0.30, 0.10, 0.08, 0.02),
    }.get(task.difficulty, (0.45, 0.25, 0.15, 0.10, 0.05))

    final_score = (
        weights[0] * outcome_score
        + weights[1] * adaptation_score
        + weights[2] * info_score
        + weights[3] * stability_score
        + weights[4] * efficiency_score
    )

    return {
        "outcome_score": round(outcome_score, 4),
        "adaptation_score": round(adaptation_score, 4),
        "info_score": round(info_score, 4),
        "stability_score": round(stability_score, 4),
        "efficiency_score": round(efficiency_score, 4),
        "final_score": round(_clamp01(final_score), 4),
    }
