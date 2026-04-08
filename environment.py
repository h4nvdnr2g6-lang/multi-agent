"""Multi-agent strategy environment with incomplete information and evolving rules."""

from __future__ import annotations

import random
import uuid
from typing import Any, Dict, List, Optional

from openenv.core.env_server import Environment

from ..graders import grade_episode
from ..models import ACTION_CHOICES, StrategyAction, StrategyObservation, StrategyState
from ..tasks import TASK_ORDER, TaskSpec, get_task

RULE_ORDER = ["expansion", "conflict", "espionage", "sanctions"]
RULE_MULTIPLIERS: Dict[str, Dict[str, float]] = {
    "expansion": {
        "harvest": 1.45,
        "attack": 0.9,
        "fortify": 0.85,
        "scout": 0.85,
        "adapt": 1.1,
        "bluff": 0.95,
        "noop": 0.6,
    },
    "conflict": {
        "harvest": 0.85,
        "attack": 1.55,
        "fortify": 1.2,
        "scout": 0.8,
        "adapt": 1.05,
        "bluff": 1.0,
        "noop": 0.55,
    },
    "espionage": {
        "harvest": 0.9,
        "attack": 1.0,
        "fortify": 0.9,
        "scout": 1.5,
        "adapt": 1.35,
        "bluff": 1.3,
        "noop": 0.55,
    },
    "sanctions": {
        "harvest": 0.75,
        "attack": 0.95,
        "fortify": 1.35,
        "scout": 1.1,
        "adapt": 1.25,
        "bluff": 1.0,
        "noop": 0.5,
    },
}


class MultiAgentStrategyEnvironment(Environment):
    """Single-agent training environment versus a hidden-policy opponent."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        self._task_cursor = 0
        self._task: TaskSpec = get_task(TASK_ORDER[0])
        self._rng = random.Random(0)

        self._agent: Dict[str, float] = {}
        self._opponent: Dict[str, float] = {}
        self._state = StrategyState()

        self._rule_sequence: List[str] = []
        self._cumulative_reward = 0.0
        self._done = False

        self._last_public_event = ""
        self._last_agent_action = "none"
        self._last_opponent_action = "none"

        self._visible_opponent_resources = 0
        self._visible_opponent_defense = 0

        self._adaptation_hits = 0
        self._rule_changes = 0
        self._info_gain = 0.0
        self._invalid_actions = 0

        self._latest_breakdown: Dict[str, float] = {
            "outcome_score": 0.0,
            "adaptation_score": 0.0,
            "info_score": 0.0,
            "stability_score": 0.0,
            "efficiency_score": 0.0,
            "final_score": 0.0,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> StrategyObservation:
        task_id = kwargs.get("task_id")
        if task_id:
            self._task = get_task(task_id)
        else:
            self._task = get_task(TASK_ORDER[self._task_cursor % len(TASK_ORDER)])
            self._task_cursor += 1

        base_seed = int(seed if seed is not None else self._task.seed)
        self._rng.seed(base_seed)

        self._rule_sequence = self._build_rule_schedule(self._task)

        self._agent = {"resources": 8.0, "defense": 5.0, "intel": 2.0}
        if self._task.difficulty == "easy":
            self._opponent = {"resources": 7.0, "defense": 4.0, "intel": 1.0}
        elif self._task.difficulty == "medium":
            self._opponent = {"resources": 8.0, "defense": 5.0, "intel": 2.0}
        else:
            self._opponent = {"resources": 9.0, "defense": 6.0, "intel": 3.0}

        self._cumulative_reward = 0.0
        self._done = False

        self._last_public_event = "The conclave opens. Rules may change over time."
        self._last_agent_action = "none"
        self._last_opponent_action = "none"

        self._adaptation_hits = 0
        self._rule_changes = 0
        self._info_gain = 0.0
        self._invalid_actions = 0

        self._state = StrategyState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_id=self._task.task_id,
            difficulty=self._task.difficulty,  # type: ignore[arg-type]
            objective=self._task.objective,
            turn=0,
            max_turns=self._task.max_turns,
            active_rule=self._rule_sequence[0],
            own_resources=int(self._agent["resources"]),
            own_defense=int(self._agent["defense"]),
            own_intel=int(self._agent["intel"]),
            visible_opponent_resources=0,
            visible_opponent_defense=0,
            cumulative_reward=0.0,
            done=False,
            history=[],
        )

        self._refresh_visible_opponent_state(force=True)

        self._latest_breakdown = grade_episode(self._task, self._build_summary())

        return self._build_observation(reward=0.0, done=False)

    def step(
        self,
        action: StrategyAction,
        timeout_s: Optional[int] = None,
        **kwargs: Any,
    ) -> StrategyObservation:
        del timeout_s, kwargs

        if self._done:
            return self._build_observation(reward=-0.01, done=True)

        self._state.step_count += 1
        self._state.turn += 1
        turn = self._state.turn
        current_rule = self._rule_sequence[turn - 1]

        if turn > 1 and self._rule_sequence[turn - 2] != current_rule:
            self._rule_changes += 1

        pre_agent_utility = self._utility(self._agent)
        pre_opp_utility = self._utility(self._opponent)

        agent_action = action.action_type if action.action_type in ACTION_CHOICES else "noop"
        opponent_action = self._choose_opponent_action(current_rule)

        reward = -0.006
        reward += 0.02 * (RULE_MULTIPLIERS[current_rule].get(agent_action, 0.8) - 1.0)

        best_actions = self._best_actions_for_rule(current_rule)
        if agent_action in best_actions:
            self._adaptation_hits += 1
            reward += 0.02
        else:
            reward -= 0.01

        pre_error = abs(self._visible_opponent_resources - self._opponent["resources"]) + abs(
            self._visible_opponent_defense - self._opponent["defense"]
        )

        agent_event, agent_invalid = self._apply_action(
            actor=self._agent,
            opponent=self._opponent,
            action=agent_action,
            current_rule=current_rule,
            is_agent=True,
        )
        opp_event, _ = self._apply_action(
            actor=self._opponent,
            opponent=self._agent,
            action=opponent_action,
            current_rule=current_rule,
            is_agent=False,
        )

        if agent_invalid:
            self._invalid_actions += 1
            reward -= 0.08

        if agent_action == self._last_agent_action:
            reward -= 0.02

        self._refresh_visible_opponent_state()

        post_error = abs(self._visible_opponent_resources - self._opponent["resources"]) + abs(
            self._visible_opponent_defense - self._opponent["defense"]
        )
        info_delta = max(0.0, pre_error - post_error)
        self._info_gain += info_delta
        reward += 0.01 * info_delta

        post_agent_utility = self._utility(self._agent)
        post_opp_utility = self._utility(self._opponent)

        utility_delta = (post_agent_utility - pre_agent_utility) - 0.7 * (
            post_opp_utility - pre_opp_utility
        )
        reward += 0.04 * utility_delta

        self._last_agent_action = agent_action
        self._last_opponent_action = opponent_action
        self._last_public_event = f"Rule={current_rule}. You: {agent_event} | Opponent: {opp_event}"

        if turn >= self._task.max_turns:
            self._done = True

        self._latest_breakdown = grade_episode(self._task, self._build_summary())
        if self._done:
            reward += 0.2 * (self._latest_breakdown["final_score"] - 0.5)

        self._cumulative_reward += reward
        self._sync_state(done=self._done)

        self._state.history.append(
            f"turn={turn} rule={current_rule} agent={agent_action} opp={opponent_action} reward={reward:+.4f}"
        )

        return self._build_observation(reward=round(float(reward), 4), done=self._done)

    @property
    def state(self) -> StrategyState:
        return self._state

    def evaluate(self) -> Dict[str, Any]:
        breakdown = grade_episode(self._task, self._build_summary())
        margin = self._final_margin()
        return {
            "task_id": self._task.task_id,
            "difficulty": self._task.difficulty,
            "score": breakdown["final_score"],
            "margin": round(margin, 4),
            "turns": self._state.turn,
            "breakdown": breakdown,
        }

    def _build_rule_schedule(self, task: TaskSpec) -> List[str]:
        schedule: List[str] = []
        current = self._rng.choice(RULE_ORDER)
        for turn in range(1, task.max_turns + 1):
            if turn > 1:
                periodic_shift = (turn - 1) % task.rule_shift_interval == 0
                random_shift = self._rng.random() < task.random_shift_chance
                if periodic_shift or random_shift:
                    candidates = [rule for rule in RULE_ORDER if rule != current]
                    current = self._rng.choice(candidates)
            schedule.append(current)
        return schedule

    def _choose_opponent_action(self, current_rule: str) -> str:
        profile = self._task.opponent_profile

        if profile == "aggressive":
            if self._opponent["resources"] >= 2 and (
                current_rule == "conflict" or self._rng.random() < 0.6
            ):
                return "attack"
            return "harvest" if self._rng.random() < 0.7 else "fortify"

        if profile == "adaptive":
            candidates = ["harvest", "attack", "fortify", "scout", "adapt"]
            best = max(candidates, key=lambda action: RULE_MULTIPLIERS[current_rule][action])
            if best == "attack" and self._opponent["resources"] < 1:
                return "harvest"
            if best == "adapt" and self._opponent["intel"] < 1:
                return "scout"
            return best

        # deceptive profile
        if self._opponent["intel"] < 2 and self._rng.random() < 0.45:
            return "scout"
        if current_rule == "espionage" and self._rng.random() < 0.45:
            return "bluff"
        if self._opponent["resources"] >= 2 and (
            self._agent["defense"] <= 4 or self._rng.random() < 0.5
        ):
            return "attack"
        return "adapt" if self._opponent["intel"] > 0 else "harvest"

    def _apply_action(
        self,
        actor: Dict[str, float],
        opponent: Dict[str, float],
        action: str,
        current_rule: str,
        is_agent: bool,
    ) -> tuple[str, bool]:
        invalid = False

        if action == "harvest":
            gain = 2 + (1 if current_rule == "expansion" else 0)
            if current_rule == "sanctions":
                gain = max(1, gain - 1)
            actor["resources"] += gain
            if current_rule == "espionage":
                actor["intel"] += 1
            return (f"harvested +{gain} resources", invalid)

        if action == "fortify":
            gain = 2 + (1 if current_rule == "sanctions" else 0)
            actor["defense"] += gain
            return (f"fortified +{gain} defense", invalid)

        if action == "scout":
            actor["intel"] += 2
            return ("gained intelligence", invalid)

        if action == "adapt":
            if actor["intel"] < 1:
                invalid = True
                return ("failed to adapt (insufficient intel)", invalid)
            actor["intel"] -= 1
            if current_rule == "expansion":
                actor["resources"] += 1
            elif current_rule == "sanctions":
                actor["defense"] += 1
            elif current_rule == "espionage":
                actor["intel"] += 1
            else:
                actor["resources"] += 0.5
            return ("adapted to current rule", invalid)

        if action == "bluff":
            if actor["intel"] < 1:
                invalid = True
                return ("bluff failed (insufficient intel)", invalid)
            actor["intel"] -= 1
            if self._rng.random() < 0.6:
                opponent["defense"] = max(0.0, opponent["defense"] - 1.0)
                return ("bluff succeeded (opponent defense disrupted)", invalid)
            return ("bluff attempted but ignored", invalid)

        if action == "attack":
            if actor["resources"] < 1:
                invalid = True
                return ("attack failed (insufficient resources)", invalid)
            actor["resources"] -= 1
            attack_power = 2.0 + actor["intel"] // 2 + (1 if current_rule == "conflict" else 0)
            guard = max(1.0, opponent["defense"] // 2)
            damage = max(0.0, attack_power - guard)
            steal = min(opponent["resources"], damage)
            opponent["resources"] -= steal
            actor["resources"] += steal
            if damage > 0:
                opponent["defense"] = max(0.0, opponent["defense"] - 1.0)
                if actor["intel"] > 0:
                    actor["intel"] -= 1
            return (f"attacked and stole {int(steal)} resources", invalid)

        if action == "noop":
            return ("took no action", False)

        invalid = True
        return ("unknown action", invalid)

    def _refresh_visible_opponent_state(self, force: bool = False) -> None:
        noise_budget = max(
            0,
            self._task.fog_noise
            - int(self._agent["intel"] // 3)
            - (1 if self._last_agent_action == "scout" else 0),
        )
        if force:
            noise_budget = self._task.fog_noise

        res_noise = self._rng.randint(-noise_budget, noise_budget) if noise_budget > 0 else 0
        def_noise = self._rng.randint(-noise_budget, noise_budget) if noise_budget > 0 else 0

        self._visible_opponent_resources = max(0, int(round(self._opponent["resources"] + res_noise)))
        self._visible_opponent_defense = max(0, int(round(self._opponent["defense"] + def_noise)))

    def _rule_hint(self) -> str:
        if self._state.turn >= self._task.max_turns:
            return "final_turn"

        next_rule = self._rule_sequence[min(self._state.turn, self._task.max_turns - 1)]
        if self._last_agent_action in {"scout", "adapt"}:
            return f"high_confidence:{next_rule}"

        fake = self._rng.choice(RULE_ORDER)
        return f"low_confidence:{fake}"

    def _best_actions_for_rule(self, rule: str) -> List[str]:
        action_values = RULE_MULTIPLIERS[rule]
        ranked = sorted(
            (a for a in ACTION_CHOICES if a != "noop"),
            key=lambda action: action_values[action],
            reverse=True,
        )
        return ranked[:2]

    def _sync_state(self, done: bool) -> None:
        self._state.active_rule = self._rule_sequence[min(self._state.turn, self._task.max_turns - 1)]
        self._state.own_resources = int(round(self._agent["resources"]))
        self._state.own_defense = int(round(self._agent["defense"]))
        self._state.own_intel = int(round(self._agent["intel"]))
        self._state.visible_opponent_resources = self._visible_opponent_resources
        self._state.visible_opponent_defense = self._visible_opponent_defense
        self._state.cumulative_reward = round(self._cumulative_reward, 4)
        self._state.done = done

    def _build_observation(self, reward: float, done: bool) -> StrategyObservation:
        current_idx = min(max(self._state.turn - 1, 0), self._task.max_turns - 1)
        current_rule = self._rule_sequence[current_idx]
        recent_start = max(0, self._state.turn - 4)
        recent_rules = self._rule_sequence[recent_start : self._state.turn or 1]

        return StrategyObservation(
            done=done,
            reward=reward,
            task_id=self._task.task_id,
            difficulty=self._task.difficulty,  # type: ignore[arg-type]
            objective=self._task.objective,
            turn=self._state.turn,
            max_turns=self._task.max_turns,
            active_rule=current_rule,
            rule_hint=self._rule_hint(),
            own_resources=int(round(self._agent["resources"])),
            own_defense=int(round(self._agent["defense"])),
            own_intel=int(round(self._agent["intel"])),
            visible_opponent_resources=self._visible_opponent_resources,
            visible_opponent_defense=self._visible_opponent_defense,
            last_public_event=self._last_public_event,
            last_agent_action=self._last_agent_action,
            last_opponent_action=self._last_opponent_action,
            recent_rule_history=recent_rules,
            allowed_actions=ACTION_CHOICES.copy(),
        )

    def _utility(self, entity: Dict[str, float]) -> float:
        return entity["resources"] + 0.7 * entity["defense"] + 0.6 * entity["intel"]

    def _final_margin(self) -> float:
        return self._utility(self._agent) - self._utility(self._opponent)

    def _build_summary(self) -> Dict[str, float]:
        return {
            "final_margin": self._final_margin(),
            "adaptation_hits": float(self._adaptation_hits),
            "rule_changes": float(max(1, self._rule_changes + 1)),
            "info_gain": float(self._info_gain),
            "invalid_actions": float(self._invalid_actions),
            "turns_used": float(max(1, self._state.turn)),
        }
