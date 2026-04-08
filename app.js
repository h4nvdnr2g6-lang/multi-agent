const state = {
  sessionId: null,
  tasks: [],
  actions: [],
  latest: null,
};

const els = {
  taskSelect: document.getElementById("task-select"),
  seedInput: document.getElementById("seed-input"),
  resetBtn: document.getElementById("reset-btn"),
  actionSelect: document.getElementById("action-select"),
  actionValue: document.getElementById("action-value"),
  stepBtn: document.getElementById("step-btn"),
  autoBtn: document.getElementById("auto-btn"),
  closeBtn: document.getElementById("close-btn"),
  sessionId: document.getElementById("session-id"),
  statusPill: document.getElementById("status-pill"),
  taskTitle: document.getElementById("task-title"),
  taskObjective: document.getElementById("task-objective"),
  taskDifficulty: document.getElementById("task-difficulty"),
  taskProfile: document.getElementById("task-profile"),
  taskFog: document.getElementById("task-fog"),
  rulePill: document.getElementById("rule-pill"),
  hintPill: document.getElementById("hint-pill"),
  turnPill: document.getElementById("turn-pill"),
  ownRes: document.getElementById("own-res"),
  ownDef: document.getElementById("own-def"),
  ownIntel: document.getElementById("own-intel"),
  oppRes: document.getElementById("opp-res"),
  oppDef: document.getElementById("opp-def"),
  oppLast: document.getElementById("opp-last"),
  ownResBar: document.getElementById("own-res-bar"),
  ownDefBar: document.getElementById("own-def-bar"),
  ownIntelBar: document.getElementById("own-intel-bar"),
  oppResBar: document.getElementById("opp-res-bar"),
  oppDefBar: document.getElementById("opp-def-bar"),
  rewardNow: document.getElementById("reward-now"),
  scoreNow: document.getElementById("score-now"),
  marginNow: document.getElementById("margin-now"),
  suggestedNow: document.getElementById("suggested-now"),
  publicEvent: document.getElementById("public-event"),
  ruleHistory: document.getElementById("rule-history"),
  turnHistory: document.getElementById("turn-history"),
  breakdownBars: document.getElementById("breakdown-bars"),
};

async function api(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    try {
      const err = await response.json();
      if (err && err.detail) message = err.detail;
    } catch (_e) {}
    throw new Error(message);
  }

  return response.json();
}

function setStatus(text, mode = "neutral") {
  els.statusPill.textContent = text;
  els.statusPill.className = `pill ${mode}`;
}

function clampPct(value, max = 30) {
  const pct = (Math.max(0, value) / max) * 100;
  return `${Math.max(0, Math.min(100, pct)).toFixed(0)}%`;
}

function renderRuleHistory(history = []) {
  els.ruleHistory.innerHTML = "";
  history.forEach((rule) => {
    const chip = document.createElement("span");
    chip.className = "tag";
    chip.textContent = rule;
    els.ruleHistory.appendChild(chip);
  });
}

function renderTurnHistory(lines = []) {
  els.turnHistory.innerHTML = "";
  [...lines].slice(-10).reverse().forEach((line) => {
    const li = document.createElement("li");
    li.textContent = line;
    els.turnHistory.appendChild(li);
  });
}

function renderBreakdown(breakdown = {}) {
  els.breakdownBars.innerHTML = "";
  const keys = [
    "outcome_score",
    "adaptation_score",
    "info_score",
    "stability_score",
    "efficiency_score",
    "final_score",
  ];

  keys.forEach((key) => {
    if (typeof breakdown[key] !== "number") return;

    const row = document.createElement("div");
    row.className = "break-row";

    const label = document.createElement("span");
    label.textContent = key.replaceAll("_", " ");

    const bar = document.createElement("div");
    bar.className = "bar";
    const fill = document.createElement("i");
    fill.style.width = `${Math.round(breakdown[key] * 100)}%`;
    bar.appendChild(fill);

    const value = document.createElement("b");
    value.textContent = breakdown[key].toFixed(3);

    row.appendChild(label);
    row.appendChild(bar);
    row.appendChild(value);
    els.breakdownBars.appendChild(row);
  });
}

function updateTaskCard(taskId) {
  const task = state.tasks.find((x) => x.task_id === taskId);
  if (!task) return;

  els.taskTitle.textContent = task.task_id;
  els.taskObjective.textContent = task.objective;
  els.taskDifficulty.textContent = `difficulty: ${task.difficulty}`;
  els.taskProfile.textContent = `opponent: ${task.opponent_profile}`;
  els.taskFog.textContent = `fog: ${task.fog_noise}`;
}

function renderPayload(payload) {
  state.latest = payload;
  state.sessionId = payload.session_id;
  els.sessionId.textContent = payload.session_id;

  const obs = payload.observation;
  const evalReport = payload.evaluation;
  const breakdown = (evalReport && evalReport.breakdown) || {};

  updateTaskCard(obs.task_id);

  els.rulePill.textContent = `Rule: ${obs.active_rule}`;
  els.hintPill.textContent = `Hint: ${obs.rule_hint}`;
  els.turnPill.textContent = `Turn: ${obs.turn} / ${obs.max_turns}`;

  els.ownRes.textContent = obs.own_resources;
  els.ownDef.textContent = obs.own_defense;
  els.ownIntel.textContent = obs.own_intel;
  els.oppRes.textContent = obs.visible_opponent_resources;
  els.oppDef.textContent = obs.visible_opponent_defense;
  els.oppLast.textContent = obs.last_opponent_action;

  els.ownResBar.style.width = clampPct(obs.own_resources, 30);
  els.ownDefBar.style.width = clampPct(obs.own_defense, 30);
  els.ownIntelBar.style.width = clampPct(obs.own_intel, 18);
  els.oppResBar.style.width = clampPct(obs.visible_opponent_resources, 30);
  els.oppDefBar.style.width = clampPct(obs.visible_opponent_defense, 30);

  els.rewardNow.textContent = Number(obs.reward || 0).toFixed(4);
  els.scoreNow.textContent = Number(evalReport?.score || 0).toFixed(4);
  els.marginNow.textContent = Number(evalReport?.margin || 0).toFixed(4);
  els.suggestedNow.textContent = payload.suggested_action || "-";

  els.publicEvent.textContent = obs.last_public_event;
  renderRuleHistory(obs.recent_rule_history || []);
  renderTurnHistory(payload.state?.history || []);
  renderBreakdown(breakdown);

  if (obs.done) {
    setStatus("Episode finished", "secondary");
  } else {
    setStatus("Episode active", "neutral");
  }
}

async function loadConfig() {
  const data = await api("/ui/tasks");
  state.tasks = data.tasks || [];
  state.actions = data.actions || [];

  els.taskSelect.innerHTML = "";
  state.tasks.forEach((task) => {
    const opt = document.createElement("option");
    opt.value = task.task_id;
    opt.textContent = `${task.task_id} (${task.difficulty})`;
    els.taskSelect.appendChild(opt);
  });

  els.actionSelect.innerHTML = "";
  state.actions.forEach((action) => {
    const opt = document.createElement("option");
    opt.value = action;
    opt.textContent = action;
    els.actionSelect.appendChild(opt);
  });

  if (state.tasks.length > 0) {
    updateTaskCard(state.tasks[0].task_id);
  }
}

async function resetEpisode() {
  setStatus("Starting...", "neutral");

  const task_id = els.taskSelect.value || null;
  const seedValue = els.seedInput.value.trim();
  const seed = seedValue ? Number(seedValue) : null;

  const payload = await api("/ui/reset", {
    method: "POST",
    body: JSON.stringify({ task_id, seed }),
  });

  renderPayload(payload);
}

async function stepEpisode(actionType) {
  if (!state.sessionId) {
    setStatus("Start an episode first", "secondary");
    return;
  }

  const action = actionType || els.actionSelect.value;
  const value = els.actionValue.value.trim() || null;

  const payload = await api("/ui/step", {
    method: "POST",
    body: JSON.stringify({
      session_id: state.sessionId,
      action_type: action,
      value,
    }),
  });

  renderPayload(payload);
}

async function autoStep() {
  if (!state.sessionId) {
    setStatus("Start an episode first", "secondary");
    return;
  }

  const payload = await api("/ui/auto-step", {
    method: "POST",
    body: JSON.stringify({ session_id: state.sessionId }),
  });

  renderPayload(payload);
}

async function closeSession() {
  if (!state.sessionId) return;

  await api(`/ui/session/${state.sessionId}`, { method: "DELETE" });

  state.sessionId = null;
  state.latest = null;
  els.sessionId.textContent = "Not started";
  setStatus("Session closed", "secondary");
}

function wireActions() {
  els.resetBtn.addEventListener("click", async () => {
    try {
      await resetEpisode();
    } catch (err) {
      setStatus(err.message, "secondary");
    }
  });

  els.stepBtn.addEventListener("click", async () => {
    try {
      await stepEpisode();
    } catch (err) {
      setStatus(err.message, "secondary");
    }
  });

  els.autoBtn.addEventListener("click", async () => {
    try {
      await autoStep();
    } catch (err) {
      setStatus(err.message, "secondary");
    }
  });

  els.closeBtn.addEventListener("click", async () => {
    try {
      await closeSession();
    } catch (err) {
      setStatus(err.message, "secondary");
    }
  });

  document.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        const action = btn.getAttribute("data-action");
        els.actionSelect.value = action;
        await stepEpisode(action);
      } catch (err) {
        setStatus(err.message, "secondary");
      }
    });
  });

  els.taskSelect.addEventListener("change", () => {
    updateTaskCard(els.taskSelect.value);
  });
}

async function init() {
  setStatus("Loading...", "neutral");
  wireActions();
  try {
    await loadConfig();
    setStatus("Ready", "neutral");
  } catch (err) {
    setStatus(err.message, "secondary");
  }
}

init();
