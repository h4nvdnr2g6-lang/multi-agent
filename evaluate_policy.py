"""Evaluate a trained Q-policy on all benchmark tasks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from strategy_env.models import ACTION_CHOICES, StrategyAction, StrategyObservation
from strategy_env.server.environment import (
    RULE_MULTIPLIERS,
    RULE_ORDER,
    MultiAgentStrategyEnvironment,
)
from strategy_env.tasks import TASK_ORDER

POLICY_PATH = Path(os.getenv("POLICY_PATH", "artifacts/q_policy.json"))
OUT_PATH = Path(os.getenv("EVAL_OUT", "artifacts/evaluation_report.json"))
EPISODES_PER_TASK = int(os.getenv("EVAL_EPISODES_PER_TASK", "25"))
SEED = int(os.getenv("EVAL_SEED", "123"))

RULE_INDEX = {rule: idx for idx, rule in enumerate(RULE_ORDER)}
TASK_INDEX = {task_id: idx for idx, task_id in enumerate(TASK_ORDER)}
ACTION_INDEX = {name: idx for idx, name in enumerate(ACTION_CHOICES)}


def _bucket(value: int, step: int, max_value: int) -> int:
    return max(0, min(max_value // step, value // step))


def encode_state(obs: StrategyObservation) -> str:
    opp_last_idx = ACTION_INDEX.get(obs.last_opponent_action, len(ACTION_CHOICES))
    resource_gap = obs.own_resources - obs.visible_opponent_resources
    defense_gap = obs.own_defense - obs.visible_opponent_defense

    key = (
        TASK_INDEX.get(obs.task_id, 0),
        RULE_INDEX.get(obs.active_rule, 0),
        _bucket(obs.turn, 2, obs.max_turns + 2),
        _bucket(obs.own_resources, 2, 20),
        _bucket(obs.own_defense, 2, 20),
        _bucket(obs.own_intel, 2, 20),
        _bucket(obs.visible_opponent_resources, 2, 20),
        _bucket(obs.visible_opponent_defense, 2, 20),
        1 if obs.rule_hint.startswith("high_confidence") else 0,
        _bucket(resource_gap + 12, 3, 24),
        _bucket(defense_gap + 12, 3, 24),
        opp_last_idx,
    )
    return "|".join(str(x) for x in key)


def _valid_action_indices(obs: StrategyObservation) -> List[int]:
    valid = set(range(len(ACTION_CHOICES)))
    if obs.own_resources < 1:
        valid.discard(ACTION_INDEX["attack"])
    if obs.own_intel < 1:
        valid.discard(ACTION_INDEX["adapt"])
        valid.discard(ACTION_INDEX["bluff"])
    if not valid:
        return [ACTION_INDEX["noop"]]
    return sorted(valid)


def _rule_fallback(obs: StrategyObservation) -> str:
    rule = obs.active_rule

    if rule == "conflict" and obs.own_resources >= 1 and obs.visible_opponent_defense <= obs.own_resources + 2:
        return "attack"
    if rule == "espionage":
        return "scout" if obs.own_intel < 3 else "bluff"
    if rule == "sanctions":
        return "fortify" if obs.own_defense < obs.visible_opponent_defense + 2 else "adapt"
    return "harvest"


def load_policy() -> Dict[str, List[float]]:
    if not POLICY_PATH.exists():
        raise FileNotFoundError(
            f"Policy file not found at {POLICY_PATH}. Run train_rl.py first."
        )
    with POLICY_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["q_table"]


def choose_action(q_table: Dict[str, List[float]], obs: StrategyObservation) -> str:
    valid = _valid_action_indices(obs)
    key = encode_state(obs)
    values = q_table.get(key)

    if not values:
        fallback = _rule_fallback(obs)
        if ACTION_INDEX[fallback] not in valid:
            return ACTION_CHOICES[valid[0]]
        return fallback

    best_q = max(values[idx] for idx in valid)
    candidates = [idx for idx in valid if abs(values[idx] - best_q) < 1e-12]
    best_idx = max(
        candidates,
        key=lambda idx: RULE_MULTIPLIERS[obs.active_rule][ACTION_CHOICES[idx]],
    )
    return ACTION_CHOICES[best_idx]


def evaluate() -> None:
    q_table = load_policy()
    env = MultiAgentStrategyEnvironment()

    task_results = []

    for task_id in TASK_ORDER:
        scores = []
        margins = []
        turns = []

        for ep in range(EPISODES_PER_TASK):
            obs = env.reset(task_id=task_id, seed=SEED + ep)
            while not obs.done:
                action = choose_action(q_table, obs)
                obs = env.step(StrategyAction(action_type=action))

            report = env.evaluate()
            scores.append(float(report["score"]))
            margins.append(float(report["margin"]))
            turns.append(int(report["turns"]))

        task_result = {
            "task_id": task_id,
            "episodes": EPISODES_PER_TASK,
            "avg_score": round(float(np.mean(scores)), 4),
            "std_score": round(float(np.std(scores)), 4),
            "avg_margin": round(float(np.mean(margins)), 4),
            "avg_turns": round(float(np.mean(turns)), 2),
        }
        task_results.append(task_result)
        print(task_result)

    average_score = round(float(np.mean([x["avg_score"] for x in task_results])), 4)

    payload = {
        "policy_path": str(POLICY_PATH),
        "episodes_per_task": EPISODES_PER_TASK,
        "average_score": average_score,
        "tasks": task_results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Average score across tasks: {average_score}")
    print(f"Saved evaluation report to {OUT_PATH}")


if __name__ == "__main__":
    evaluate()
