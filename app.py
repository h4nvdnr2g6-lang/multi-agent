"""FastAPI app for strategy environment + interactive frontend playground."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openenv.core.env_server import create_fastapi_app
from pydantic import BaseModel

from ..models import ACTION_CHOICES, StrategyAction, StrategyObservation
from ..tasks import TASK_ORDER, TASKS
from .environment import RULE_MULTIPLIERS, MultiAgentStrategyEnvironment

app = create_fastapi_app(
    MultiAgentStrategyEnvironment,
    StrategyAction,
    StrategyObservation,
)

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"

if ASSETS_DIR.exists():
    app.mount("/playground/assets", StaticFiles(directory=str(ASSETS_DIR)), name="playground-assets")


class UiResetRequest(BaseModel):
    task_id: Optional[str] = None
    seed: Optional[int] = None


class UiStepRequest(BaseModel):
    session_id: str
    action_type: str
    value: Optional[str] = None


class UiSessionRequest(BaseModel):
    session_id: str


_UI_ENVS: Dict[str, MultiAgentStrategyEnvironment] = {}
_UI_OBS: Dict[str, StrategyObservation] = {}


def _get_env(session_id: str) -> MultiAgentStrategyEnvironment:
    env = _UI_ENVS.get(session_id)
    if env is None:
        raise HTTPException(status_code=404, detail=f"Unknown session_id '{session_id}'")
    return env


def _get_obs(session_id: str) -> StrategyObservation:
    obs = _UI_OBS.get(session_id)
    if obs is None:
        raise HTTPException(status_code=404, detail=f"No observation cached for session '{session_id}'")
    return obs


def _suggest_action(obs: StrategyObservation) -> str:
    if obs.done:
        return "noop"

    if obs.own_resources < 1 and obs.active_rule == "conflict":
        return "harvest"

    if obs.active_rule == "espionage":
        if obs.own_intel < 2:
            return "scout"
        return "bluff"

    if obs.active_rule == "sanctions":
        if obs.own_intel > 0 and obs.own_defense >= obs.visible_opponent_defense:
            return "adapt"
        return "fortify"

    if obs.active_rule == "conflict":
        if obs.own_resources > 0 and obs.visible_opponent_defense <= obs.own_resources + 2:
            return "attack"
        if obs.own_defense < obs.visible_opponent_defense:
            return "fortify"
        return "harvest"

    # expansion
    if obs.own_resources < obs.visible_opponent_resources + 2:
        return "harvest"
    if obs.own_intel < 2:
        return "scout"
    return "adapt"


def _normalize_action(action_name: str) -> str:
    normalized = (action_name or "").strip().lower()
    if normalized in ACTION_CHOICES:
        return normalized
    return "noop"


def _step_response(session_id: str, env: MultiAgentStrategyEnvironment, obs: StrategyObservation) -> Dict[str, object]:
    suggested = _suggest_action(obs)
    if suggested not in obs.allowed_actions:
        suggested = "noop"

    return {
        "session_id": session_id,
        "observation": obs.model_dump(),
        "state": env.state.model_dump(),
        "evaluation": env.evaluate(),
        "done": bool(obs.done),
        "suggested_action": suggested,
    }


@app.get("/playground")
def playground() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)


@app.get("/ui/tasks")
def ui_tasks() -> Dict[str, object]:
    tasks = []
    for task_id in TASK_ORDER:
        task = TASKS[task_id]
        tasks.append(
            {
                "task_id": task.task_id,
                "difficulty": task.difficulty,
                "objective": task.objective,
                "max_turns": task.max_turns,
                "rule_shift_interval": task.rule_shift_interval,
                "random_shift_chance": task.random_shift_chance,
                "opponent_profile": task.opponent_profile,
                "fog_noise": task.fog_noise,
                "target_margin": task.target_margin,
            }
        )
    return {"tasks": tasks, "actions": ACTION_CHOICES, "rules": list(RULE_MULTIPLIERS.keys())}


@app.post("/ui/reset")
def ui_reset(payload: UiResetRequest) -> Dict[str, object]:
    if payload.task_id and payload.task_id not in TASK_ORDER:
        raise HTTPException(status_code=422, detail=f"Invalid task_id '{payload.task_id}'")

    env = MultiAgentStrategyEnvironment()

    kwargs: Dict[str, object] = {}
    if payload.task_id:
        kwargs["task_id"] = payload.task_id
    if payload.seed is not None:
        kwargs["seed"] = payload.seed

    obs = env.reset(**kwargs)
    session_id = str(uuid.uuid4())
    _UI_ENVS[session_id] = env
    _UI_OBS[session_id] = obs

    return _step_response(session_id, env, obs)


@app.post("/ui/step")
def ui_step(payload: UiStepRequest) -> Dict[str, object]:
    env = _get_env(payload.session_id)
    current_obs = _get_obs(payload.session_id)

    action_name = _normalize_action(payload.action_type)
    if action_name not in current_obs.allowed_actions:
        action_name = "noop"

    obs = env.step(StrategyAction(action_type=action_name, value=payload.value))
    _UI_OBS[payload.session_id] = obs

    return _step_response(payload.session_id, env, obs)


@app.post("/ui/auto-step")
def ui_auto_step(payload: UiSessionRequest) -> Dict[str, object]:
    env = _get_env(payload.session_id)
    current_obs = _get_obs(payload.session_id)

    action_name = _suggest_action(current_obs)
    if action_name not in current_obs.allowed_actions:
        action_name = "noop"

    obs = env.step(StrategyAction(action_type=action_name))
    _UI_OBS[payload.session_id] = obs

    result = _step_response(payload.session_id, env, obs)
    result["auto_action"] = action_name
    return result


@app.get("/ui/state/{session_id}")
def ui_state(session_id: str) -> Dict[str, object]:
    env = _get_env(session_id)
    obs = _get_obs(session_id)
    return _step_response(session_id, env, obs)


@app.delete("/ui/session/{session_id}")
def ui_close_session(session_id: str) -> Dict[str, object]:
    _UI_ENVS.pop(session_id, None)
    _UI_OBS.pop(session_id, None)
    return {"closed": True, "session_id": session_id}
