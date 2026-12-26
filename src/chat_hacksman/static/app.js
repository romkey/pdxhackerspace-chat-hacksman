const el = (id) => document.getElementById(id);

// When the session runs out, an API call answers 401: go to the login page.
const originalFetch = window.fetch.bind(window);
window.fetch = async (...args) => {
  const response = await originalFetch(...args);
  const url = typeof args[0] === "string" ? args[0] : args[0]?.url || "";
  if (response.status === 401 && url.startsWith("/api/")) {
    window.location.assign("/login?next=" + encodeURIComponent(window.location.pathname));
  }
  return response;
};

const fields = {
  llmServer: el("llm-server"),
  modelSelect: el("model-select"),
  refreshModels: el("refresh-models"),
  systemPrompt: el("system-prompt"),
  temperature: el("temperature"),
  topP: el("top-p"),
  maxTokens: el("max-tokens"),
  seed: el("seed"),
  status: el("status"),
  question: el("question"),
  composer: el("composer"),
  ask: el("ask"),
  metrics: el("metrics"),
  performanceChart: el("performance-chart"),
  timingAverages: el("timing-averages"),
  history: el("history"),
  feedbackList: el("feedback-list"),
  refreshFeedback: el("refresh-feedback"),
  diagnostics: el("diagnostics"),
  footerMeta: el("footer-meta"),
  topicButtons: el("topic-buttons"),
  ragCollections: el("rag-collections"),
  conversation: el("conversation"),
  temporaryChat: el("temporary-chat"),
  debugMode: el("debug-mode"),
  users: el("users"),
  historyUser: el("history-user"),
  feedbackUser: el("feedback-user"),
};
// From /api/whoami. Admins change the settings and see everyone's history,
// feedback and the users list; the server enforces this, the page follows it.
let isAdmin = false;
let availableRagCollections = [];
let availableModels = [];
let defaultModel = "";
// This conversation's turns, kept in the page only: reloading forgets them.
// Each is {index, question, answer, sources, citations, answered, pending,
// failed, status, timings, historyId, model, grade, view}. grade is the
// answer's own grading form's state; view is the turn's DOM nodes, built
// once, so streaming one answer doesn't wipe a note typed into another's form.
let conversation = [];
// True while an answer is on its way; one question at a time.
let asking = false;
const HISTORY_TURNS_SENT = 12;
// The admin's debug choice, kept in this browser only.
const DEBUG_KEY = "chatHacksman.debug";
const PERFORMANCE_HISTORY_LIMIT = 20;
const diagnosticsState = {
  health: { status: "unknown", checkedAt: null, error: null },
  topics: {
    loadedAt: null,
    interestsCount: 0,
    trainingTopicsCount: 0,
    allTopicsCount: 0,
    error: null,
  },
  rag: {
    temporaryChat: false,
    availableCollections: [],
    enabledCollections: [],
    lastContextChunks: 0,
    lastContextCollections: [],
    lastAskedAt: null,
    lastError: null,
  },
  performance: {
    totalLatencyMs: null,
    ragLatencyMs: null,
    llmLatencyMs: null,
    promptTokens: null,
    completionTokens: null,
    totalTokens: null,
    tokensPerSecond: null,
  },
  performanceHistory: [],
};

function isoNow() {
  return new Date().toISOString();
}

function showStatus(msg) {
  if (fields.status) {
    fields.status.textContent = msg;
  }
}

function setActiveTab(tabId) {
  const tabButtons = Array.from(document.querySelectorAll("[data-tab-target]"));
  const tabPanels = Array.from(document.querySelectorAll("[data-tab-panel]"));
  tabButtons.forEach((button) => {
    button.classList.toggle("active", button.dataset.tabTarget === tabId);
  });
  tabPanels.forEach((panel) => {
    panel.hidden = panel.dataset.tabPanel !== tabId;
  });
}

function formatRelativeTime(isoTime) {
  const timestamp = Date.parse(isoTime || "");
  if (Number.isNaN(timestamp)) {
    return "unknown";
  }
  const diffMs = Math.max(0, Date.now() - timestamp);
  const seconds = Math.floor(diffMs / 1000);
  if (seconds < 60) {
    return `${seconds} second${seconds === 1 ? "" : "s"} ago`;
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return `${minutes} minute${minutes === 1 ? "" : "s"} ago`;
  }
  const hours = Math.floor(minutes / 60);
  if (hours < 24) {
    return `${hours} hour${hours === 1 ? "" : "s"} ago`;
  }
  const days = Math.floor(hours / 24);
  return `${days} day${days === 1 ? "" : "s"} ago`;
}

async function loadLlmStatus() {
  if (!fields.llmServer) {
    return;
  }
  const response = await fetch("/api/llm/status");
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const item = await response.json();
  const statusLabel = item.available ? "up" : "down";
  const relative = formatRelativeTime(item.last_changed_at);
  fields.llmServer.textContent = `LLM server: ${item.url} (${statusLabel}, changed ${relative})`;
  fields.llmServer.title = `Last changed: ${new Date(item.last_changed_at).toLocaleString()}`;
}

function initHelpTips() {
  const tipButtons = Array.from(document.querySelectorAll(".help-tip"));
  let tooltip = document.getElementById("floating-help-tooltip");
  if (!tooltip) {
    tooltip = document.createElement("div");
    tooltip.id = "floating-help-tooltip";
    tooltip.className = "floating-tooltip";
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
  }
  let activeButton = null;

  const hideTooltip = () => {
    tooltip.hidden = true;
    if (activeButton) {
      activeButton.setAttribute("aria-expanded", "false");
      activeButton = null;
    }
  };

  const showTooltipForButton = (button) => {
    const text = button.dataset.help || "No help available.";
    tooltip.textContent = text;
    const rect = button.getBoundingClientRect();
    tooltip.hidden = false;

    const margin = 8;
    let top = rect.bottom + margin;
    let left = rect.left;
    const tooltipRect = tooltip.getBoundingClientRect();
    if (left + tooltipRect.width > window.innerWidth - margin) {
      left = Math.max(margin, window.innerWidth - tooltipRect.width - margin);
    }
    if (top + tooltipRect.height > window.innerHeight - margin) {
      top = Math.max(margin, rect.top - tooltipRect.height - margin);
    }
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  };

  const hideAll = () => {
    hideTooltip();
  };

  tipButtons.forEach((button) => {
    if (!button.dataset.help) {
      return;
    }
    button.setAttribute("aria-label", "Show help");
    button.setAttribute("aria-expanded", "false");
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      if (activeButton === button && !tooltip.hidden) {
        hideTooltip();
        return;
      }
      hideTooltip();
      activeButton = button;
      button.setAttribute("aria-expanded", "true");
      showTooltipForButton(button);
    });
  });

  document.addEventListener("click", hideAll);
  window.addEventListener("resize", hideAll);
  window.addEventListener("scroll", hideAll, true);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      hideAll();
    }
  });
}

async function copyDiagnostics() {
  const enabledRagCollections = Array.from(
    fields.ragCollections.querySelectorAll("input[type='checkbox']:checked")
  ).map((input) => input.value);

  const payload = {
    copied_at: isoNow(),
    ui_settings: {
      model: getCurrentModel() || `(default) ${defaultModel}`,
      enabled_rag_collections: enabledRagCollections,
    },
    diagnostics: diagnosticsState,
    diagnostics_text: fields.diagnostics.textContent,
  };

  const text = JSON.stringify(payload, null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    showStatus("Diagnostics copied to clipboard.");
    return;
  }

  // Fallback for environments where Clipboard API is unavailable.
  const temp = document.createElement("textarea");
  temp.value = text;
  document.body.appendChild(temp);
  temp.select();
  document.execCommand("copy");
  document.body.removeChild(temp);
  showStatus("Diagnostics copied to clipboard (fallback mode).");
}

function renderDiagnostics() {
  if (!fields.diagnostics) {
    return;
  }
  const healthLine = [
    "[health]",
    `status=${diagnosticsState.health.status}`,
    `checked_at=${diagnosticsState.health.checkedAt || "n/a"}`,
    diagnosticsState.health.error ? `error=${diagnosticsState.health.error}` : "",
  ]
    .filter(Boolean)
    .join(" ");

  const topicsLine = [
    "[topics]",
    `loaded_at=${diagnosticsState.topics.loadedAt || "n/a"}`,
    `interests=${diagnosticsState.topics.interestsCount}`,
    `training_topics=${diagnosticsState.topics.trainingTopicsCount}`,
    `all_topics=${diagnosticsState.topics.allTopicsCount}`,
    diagnosticsState.topics.error ? `error=${diagnosticsState.topics.error}` : "",
  ]
    .filter(Boolean)
    .join(" ");

  const ragLine = [
    "[rag]",
    `temporary_chat=${diagnosticsState.rag.temporaryChat}`,
    `available=${diagnosticsState.rag.availableCollections.length}`,
    `enabled=${diagnosticsState.rag.enabledCollections.length}`,
    `last_chunks=${diagnosticsState.rag.lastContextChunks}`,
    `last_collections=${diagnosticsState.rag.lastContextCollections.join(",") || "none"}`,
    `last_asked_at=${diagnosticsState.rag.lastAskedAt || "n/a"}`,
    diagnosticsState.rag.lastError ? `error=${diagnosticsState.rag.lastError}` : "",
  ]
    .filter(Boolean)
    .join(" ");

  const perfLine = [
    "[performance]",
    `total_ms=${diagnosticsState.performance.totalLatencyMs ?? "n/a"}`,
    `rag_ms=${diagnosticsState.performance.ragLatencyMs ?? "n/a"}`,
    `llm_ms=${diagnosticsState.performance.llmLatencyMs ?? "n/a"}`,
    `prompt_tokens=${diagnosticsState.performance.promptTokens ?? "n/a"}`,
    `completion_tokens=${diagnosticsState.performance.completionTokens ?? "n/a"}`,
    `tokens_per_sec=${diagnosticsState.performance.tokensPerSecond ?? "n/a"}`,
  ]
    .filter(Boolean)
    .join(" ");

  fields.diagnostics.textContent = [healthLine, topicsLine, ragLine, perfLine].join("\n");
}

function renderMetrics() {
  if (!fields.metrics) {
    return;
  }
  const perf = diagnosticsState.performance;
  fields.metrics.textContent = [
    `total_latency_ms: ${perf.totalLatencyMs ?? "n/a"}`,
    `rag_latency_ms: ${perf.ragLatencyMs ?? "n/a"}`,
    `llm_latency_ms: ${perf.llmLatencyMs ?? "n/a"}`,
    `prompt_tokens: ${perf.promptTokens ?? "n/a"}`,
    `completion_tokens: ${perf.completionTokens ?? "n/a"}`,
    `total_tokens: ${perf.totalTokens ?? "n/a"}`,
    `tokens_per_second: ${perf.tokensPerSecond ?? "n/a"}`,
  ].join("\n");
}

// What each timing stage is, for the per-answer line and the averages table.
const STAGE_LABELS = {
  rewrite: "rewrite",
  embed: "embed",
  qdrant: "qdrant",
  rerank: "rerank",
  select: "select",
  events: "events",
  llm: "llm",
  first_token: "first token",
  finish: "finish",
  total: "total",
};

// Parts of a stage ("qdrant:hs_member", "llm:thinking"), by their part name.
const PART_LABELS = {
  // Model time in rounds that ended in tool calls, and the tools' own time.
  "llm:tool_round": "tool round",
  "llm:tool": "tool",
  "llm:prompt": "prompt",
  // Part of prompt, as the LLM server measured it: not a phase of its own.
  "llm:server_prompt": "server",
  "llm:thinking": "thinking",
  "llm:writing": "writing",
};

function partLabel(stage) {
  return PART_LABELS[stage] || stage.slice(stage.indexOf(":") + 1);
}

function stageLabel(stage) {
  if (stage === "llm:server_prompt") {
    return `    ${partLabel(stage)}`;
  }
  if (stage.includes(":")) {
    return `  ${partLabel(stage)}`;
  }
  return STAGE_LABELS[stage] || stage;
}

function formatMs(ms) {
  if (typeof ms !== "number") {
    return "n/a";
  }
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

// One line for a turn: "... · qdrant 45 ms (hs_catalog 20 ms, hs_member 25 ms) ·
// llm 20.1 s (prompt 1.2 s [server 0.9 s], thinking 8.8 s, writing 10.1 s) · ...".
// A single collection's part repeats its stage, so it's left out; the
// server's own prompt time is part of prompt, so it's shown inside it.
function timingSummary(timings) {
  const entries = Object.entries(timings || {});
  if (!entries.length) {
    return "";
  }
  return entries
    .filter(([stage]) => !stage.includes(":"))
    .map(([stage, ms]) => {
      let text = `${STAGE_LABELS[stage] || stage} ${formatMs(ms)}`;
      const parts = entries.filter(
        ([name]) => name.startsWith(`${stage}:`) && name !== "llm:server_prompt"
      );
      if (parts.length > 1 || (parts.length === 1 && stage !== "qdrant")) {
        const serverPrompt = timings["llm:server_prompt"];
        const described = parts.map(([name, value]) => {
          const server =
            name === "llm:prompt" && typeof serverPrompt === "number"
              ? ` [server ${formatMs(serverPrompt)}]`
              : "";
          return `${partLabel(name)} ${formatMs(value)}${server}`;
        });
        text += ` (${described.join(", ")})`;
      }
      return text;
    })
    .join(" · ");
}

let timingStats = null;

function renderTimingAverages() {
  const box = fields.timingAverages;
  if (!box) {
    return;
  }
  box.replaceChildren();
  if (!timingStats || !timingStats.stages.length) {
    const empty = document.createElement("p");
    empty.className = "muted";
    empty.textContent = "No chats timed yet.";
    box.append(empty);
    return;
  }
  const summary = document.createElement("p");
  summary.className = "muted";
  summary.textContent =
    `${timingStats.chats} chat${timingStats.chats === 1 ? "" : "s"} timed` +
    (timingStats.since ? ` since ${new Date(timingStats.since).toLocaleString()}` : "") +
    (timingStats.errors ? `, ${timingStats.errors} failed` : "");
  const table = document.createElement("table");
  table.className = "timing-table";
  const head = table.createTHead().insertRow();
  for (const title of ["stage", "average", "min", "max", "last", "count"]) {
    const th = document.createElement("th");
    th.textContent = title;
    head.append(th);
  }
  const body = table.createTBody();
  for (const row of timingStats.stages) {
    const tr = body.insertRow();
    if (["qdrant", "rerank"].includes(row.stage)) {
      tr.className = "timing-key";
    }
    const cells = [
      stageLabel(row.stage),
      formatMs(row.average_ms),
      formatMs(row.min_ms),
      formatMs(row.max_ms),
      formatMs(row.last_ms),
      String(row.count),
    ];
    for (const value of cells) {
      tr.insertCell().textContent = value;
    }
  }
  box.append(summary, table);
}

function updateTimingStats(stats) {
  if (stats) {
    timingStats = stats;
    renderTimingAverages();
  }
}

async function loadTimingStats() {
  try {
    const response = await fetch("/api/timings");
    if (response.ok) {
      updateTimingStats(await response.json());
    }
  } catch {
    // Averages are optional; the chat works without them.
  }
}

async function resetTimingStats() {
  const response = await fetch("/api/timings", { method: "DELETE" });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  updateTimingStats(await response.json());
  showStatus("Timing averages reset.");
}

function buildSparkline(values) {
  if (!values.length) {
    return "n/a";
  }
  const bars = ["▁", "▂", "▃", "▄", "▅", "▆", "▇", "█"];
  const min = Math.min(...values);
  const max = Math.max(...values);
  const range = max - min;
  if (range === 0) {
    return bars[3].repeat(values.length);
  }
  return values
    .map((value) => {
      const normalized = (value - min) / range;
      const index = Math.max(0, Math.min(bars.length - 1, Math.round(normalized * (bars.length - 1))));
      return bars[index];
    })
    .join("");
}

function renderPerformanceChart() {
  if (!fields.performanceChart) {
    return;
  }
  const history = diagnosticsState.performanceHistory;
  if (!history.length) {
    fields.performanceChart.textContent = "No query metrics yet.";
    return;
  }
  const latencySeries = history
    .map((entry) => entry.totalLatencyMs)
    .filter((value) => typeof value === "number");
  const tpsSeries = history
    .map((entry) => entry.tokensPerSecond)
    .filter((value) => typeof value === "number");

  const latest = history[history.length - 1];
  fields.performanceChart.textContent = [
    `queries_tracked: ${history.length}`,
    `latency_ms   ${buildSparkline(latencySeries)}  latest=${latest.totalLatencyMs ?? "n/a"}`,
    `tokens/sec   ${buildSparkline(tpsSeries)}  latest=${latest.tokensPerSecond ?? "n/a"}`,
  ].join("\n");
}

function currentSettingsPayload() {
  const seedValue = fields.seed.value.trim();
  const enabledRagCollections = Array.from(
    fields.ragCollections.querySelectorAll("input[type='checkbox']:checked")
  ).map((input) => input.value);
  diagnosticsState.rag.enabledCollections = enabledRagCollections;
  diagnosticsState.rag.temporaryChat = fields.temporaryChat.checked;
  renderDiagnostics();
  return {
    model: getCurrentModel(),
    system_prompt: fields.systemPrompt.value,
    enabled_rag_collections: enabledRagCollections,
    tweaks: {
      temperature: Number(fields.temperature.value),
      top_p: Number(fields.topP.value),
      max_tokens: Number(fields.maxTokens.value),
      seed: seedValue ? Number(seedValue) : null,
    },
  };
}

function getCurrentModel() {
  // "" means the server's default (LLM_MODEL).
  return fields.modelSelect ? fields.modelSelect.value.trim() : "";
}

function populateModelSelect(selectedModel) {
  if (!fields.modelSelect) {
    return;
  }
  const chosen = (selectedModel || "").trim();
  fields.modelSelect.innerHTML = "";
  const defaultOption = document.createElement("option");
  defaultOption.value = "";
  defaultOption.textContent = defaultModel ? `Default (${defaultModel})` : "Default (server's first model)";
  fields.modelSelect.appendChild(defaultOption);

  const models = [...availableModels];
  if (chosen && !models.includes(chosen)) {
    models.unshift(chosen);
  }
  models.forEach((modelName) => {
    const option = document.createElement("option");
    option.value = modelName;
    option.textContent = modelName;
    fields.modelSelect.appendChild(option);
  });
  fields.modelSelect.value = chosen;
}

async function loadAvailableModels() {
  const response = await fetch("/api/models");
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const data = await response.json();
  availableModels = data.models || [];
  defaultModel = data.default_model || "";
  populateModelSelect(getCurrentModel());
  if (data.error) {
    showStatus(`Model list fetch issue: ${data.error}`);
  } else {
    showStatus(`Loaded ${availableModels.length} models.`);
  }
}

function applySettings(settings) {
  if (
    !fields.systemPrompt ||
    !fields.temperature ||
    !fields.topP ||
    !fields.maxTokens ||
    !fields.seed
  ) {
    return;
  }
  fields.systemPrompt.value = settings.system_prompt;
  fields.temperature.value = settings.tweaks.temperature;
  fields.topP.value = settings.tweaks.top_p;
  fields.maxTokens.value = settings.tweaks.max_tokens;
  fields.seed.value = settings.tweaks.seed ?? "";
  renderRagCollectionCheckboxes(
    availableRagCollections,
    settings.enabled_rag_collections || []
  );
  populateModelSelect(settings.model);
}

async function loadSettings() {
  const response = await fetch("/api/settings");
  const data = await response.json();
  applySettings(data);
  try {
    await loadAvailableModels();
  } catch (err) {
    showStatus(`Model list unavailable: ${err instanceof Error ? err.message : String(err)}`);
  }
  populateModelSelect(data.model);
  diagnosticsState.rag.enabledCollections = data.enabled_rag_collections || [];
  renderDiagnostics();
}

function renderRagCollectionCheckboxes(availableCollections, enabledCollections) {
  fields.ragCollections.innerHTML = "";
  if (!availableCollections.length) {
    fields.ragCollections.textContent =
      "No Qdrant collections configured. Set RAG_COLLECTIONS or RAG_COLLECTION_1..5.";
    return;
  }

  const enabledSet = new Set(enabledCollections);
  diagnosticsState.rag.availableCollections = availableCollections;
  diagnosticsState.rag.enabledCollections = enabledCollections;
  availableCollections.forEach((collectionName) => {
    const wrapper = document.createElement("label");
    wrapper.className = "muted";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = collectionName;
    checkbox.checked = enabledSet.has(collectionName);
    checkbox.addEventListener("change", () => {
      diagnosticsState.rag.enabledCollections = Array.from(
        fields.ragCollections.querySelectorAll("input[type='checkbox']:checked")
      ).map((input) => input.value);
      renderDiagnostics();
    });
    wrapper.appendChild(checkbox);
    wrapper.append(` ${collectionName}`);
    fields.ragCollections.appendChild(wrapper);
  });
  renderDiagnostics();
}

async function loadRagCollections() {
  const response = await fetch("/api/rag/collections");
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const data = await response.json();
  availableRagCollections = data.available_collections || [];
  renderRagCollectionCheckboxes(
    availableRagCollections,
    data.enabled_collections || []
  );
  renderDiagnostics();
}

async function saveSettings() {
  const response = await fetch("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(currentSettingsPayload()),
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Save failed: ${body}`);
  }
  const data = await response.json();
  applySettings(data);
}

async function loadTopics() {
  fields.topicButtons.innerHTML = "";
  try {
    const response = await fetch("/api/topics");
    if (!response.ok) {
      throw new Error(await response.text());
    }
    const data = await response.json();
    const topics = data.all_topics || [];
    topics.forEach((topic) => {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = topic;
      button.addEventListener("click", () => askSuggested(topic));
      fields.topicButtons.appendChild(button);
    });
    diagnosticsState.topics.loadedAt = isoNow();
    diagnosticsState.topics.interestsCount = (data.interests || []).length;
    diagnosticsState.topics.trainingTopicsCount = (data.training_topics || []).length;
    diagnosticsState.topics.allTopicsCount = topics.length;
    diagnosticsState.topics.error = null;
    renderDiagnostics();
    showStatus(
      `Loaded interests=${(data.interests || []).length}, training_topics=${(data.training_topics || []).length}.`
    );
  } catch (err) {
    diagnosticsState.topics.error = err instanceof Error ? err.message : String(err);
    renderDiagnostics();
    showStatus(`Topic load failed: ${diagnosticsState.topics.error}`);
  }
}

async function loadHistory() {
  const response = await fetch(listUrl("/api/history", 30, fields.historyUser));
  if (!response.ok) {
    fields.history.textContent = "Unable to load history.";
    return;
  }
  const rows = await response.json();
  fields.history.innerHTML = "";
  if (!rows.length) {
    fields.history.textContent = "No chat history yet.";
    return;
  }
  rows.forEach((item) => {
    const wrapper = document.createElement("article");
    wrapper.className = "history-item";

    const meta = document.createElement("div");
    meta.className = "history-meta";
    const promptPart = item.prompt_id ? ` | prompt #${item.prompt_id}` : "";
    meta.textContent = `${item.created_at}${userPart(item)} | ${item.model}${promptPart}`;
    wrapper.appendChild(meta);

    const qa = document.createElement("pre");
    qa.className = "history-qa";
    qa.textContent = `Q: ${item.question}\n\nA: ${item.answer}`;
    wrapper.appendChild(qa);

    const lastMetrics = item.config_snapshot?.last_metrics;
    if (lastMetrics) {
      const perf = document.createElement("div");
      perf.className = "history-meta";
      perf.textContent =
        `latency=${lastMetrics.total_latency_ms ?? "n/a"}ms, ` +
        `tokens/sec=${lastMetrics.tokens_per_second ?? "n/a"}, ` +
        `chunks=${lastMetrics.context_chunks_used ?? "n/a"}`;
      wrapper.appendChild(perf);
    }

    const timing = timingSummary(item.timings);
    if (timing) {
      const line = document.createElement("div");
      line.className = "history-meta";
      line.textContent = `⏱ ${timing}`;
      wrapper.appendChild(line);
    }

    if (typeof item.system_prompt === "string" && item.system_prompt.trim()) {
      const promptToggle = document.createElement("button");
      promptToggle.type = "button";
      promptToggle.className = "history-prompt-toggle";
      promptToggle.textContent = "View prompt";
      promptToggle.setAttribute("aria-expanded", "false");

      const promptBody = document.createElement("pre");
      promptBody.className = "history-prompt";
      promptBody.hidden = true;
      promptBody.textContent = item.system_prompt;

      promptToggle.addEventListener("click", () => {
        const isOpen = !promptBody.hidden;
        promptBody.hidden = isOpen;
        promptToggle.textContent = isOpen ? "View prompt" : "Hide prompt";
        promptToggle.setAttribute("aria-expanded", isOpen ? "false" : "true");
      });

      wrapper.appendChild(promptToggle);
      wrapper.appendChild(promptBody);
    }

    fields.history.appendChild(wrapper);
  });
}

async function loadFeedback() {
  if (!fields.feedbackList) {
    return;
  }
  const response = await fetch(listUrl("/api/feedback", 50, fields.feedbackUser));
  if (!response.ok) {
    fields.feedbackList.textContent = "Unable to load feedback.";
    return;
  }
  const rows = await response.json();
  fields.feedbackList.innerHTML = "";
  if (!rows.length) {
    fields.feedbackList.textContent = "No feedback yet.";
    return;
  }

  rows.forEach((item) => {
    const wrapper = document.createElement("article");
    wrapper.className = "history-item";

    const meta = document.createElement("div");
    meta.className = "history-meta";
    const rating = item.rating === "up" ? "👍" : "👎";
    const linkPart = item.history_id ? ` | history_id=${item.history_id}` : "";
    meta.textContent = `${item.created_at}${userPart(item)} | ${rating} ${item.model}${linkPart}`;
    wrapper.appendChild(meta);

    const qa = document.createElement("pre");
    qa.className = "history-qa";
    const note = item.text ? `Feedback: ${item.text}\n\n` : "";
    qa.textContent = `${note}Q: ${item.question}\n\nA: ${item.answer}`;
    wrapper.appendChild(qa);

    fields.feedbackList.appendChild(wrapper);
  });
}

async function clearHistory(everyone) {
  const question = everyone
    ? "Clear EVERYONE's saved chat history? This cannot be undone."
    : "Clear your saved chat history? This cannot be undone.";
  if (!window.confirm(question)) {
    return;
  }
  const response = await fetch(everyone ? "/api/history?all=true" : "/api/history", {
    method: "DELETE",
  });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const data = await response.json();
  diagnosticsState.performanceHistory = [];
  renderPerformanceChart();
  await loadHistory();
  showStatus(`History cleared (${data.deleted_rows ?? 0} records).`);
  if (isAdmin) {
    await loadUsers();
  }
}

// The list URL for history or feedback: an admin's choice of user, if any.
function listUrl(path, limit, select) {
  const params = new URLSearchParams({ limit: String(limit) });
  if (isAdmin && select && select.value) {
    params.set("user", select.value);
  }
  return `${path}?${params}`;
}

// Who a history or feedback row belongs to, for admins, who see everyone's.
function userPart(item) {
  if (!isAdmin) {
    return "";
  }
  return ` | ${item.username ?? "(no user recorded)"}`;
}

function applyRole() {
  document.querySelectorAll(".admin-only").forEach((node) => {
    node.hidden = !isAdmin;
  });
  document.querySelectorAll(".not-admin-only").forEach((node) => {
    node.hidden = isAdmin;
  });
  // Members have no settings panel: the chat and the sidebar take the width.
  const layout = el("layout");
  if (layout) {
    layout.classList.toggle("no-settings", !isAdmin);
  }
}

function fillUserSelect(select, users, everyoneLabel) {
  if (!select) {
    return;
  }
  const chosen = select.value;
  select.innerHTML = "";
  const everyone = document.createElement("option");
  everyone.value = "";
  everyone.textContent = everyoneLabel;
  select.appendChild(everyone);
  users.forEach((user) => {
    const option = document.createElement("option");
    option.value = user.username;
    option.textContent = user.username;
    select.appendChild(option);
  });
  select.value = users.some((user) => user.username === chosen) ? chosen : "";
}

function formatWhen(iso) {
  return iso ? `${new Date(iso).toLocaleString()} (${formatRelativeTime(iso)})` : "never";
}

async function loadUsers() {
  if (!isAdmin || !fields.users) {
    return;
  }
  const response = await fetch("/api/users");
  if (!response.ok) {
    fields.users.textContent = "Unable to load users.";
    return;
  }
  const users = await response.json();
  fillUserSelect(fields.historyUser, users, "Everyone's history");
  fillUserSelect(fields.feedbackUser, users, "Everyone's feedback");
  fields.users.innerHTML = "";
  if (!users.length) {
    fields.users.textContent = "Nobody has logged in yet.";
    return;
  }
  const table = document.createElement("table");
  table.className = "users-table";
  const head = table.createTHead().insertRow();
  ["User", "Last login", "Chats", "Last chat", "👍", "👎", ""].forEach((label) => {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  });
  const body = table.createTBody();
  users.forEach((user) => {
    const row = body.insertRow();
    const name = row.insertCell();
    name.textContent = user.username;
    if (user.is_admin) {
      const badge = document.createElement("span");
      badge.className = "admin-badge";
      badge.textContent = "admin";
      name.appendChild(badge);
    }
    row.insertCell().textContent = formatWhen(user.last_login_at);
    const chats = row.insertCell();
    chats.className = "num";
    chats.textContent = String(user.chats);
    row.insertCell().textContent = formatWhen(user.last_chat_at);
    const up = row.insertCell();
    up.className = "num";
    up.textContent = String(user.feedback_up);
    const down = row.insertCell();
    down.className = "num";
    down.textContent = String(user.feedback_down);
    const actions = row.insertCell();
    const showHistory = document.createElement("button");
    showHistory.type = "button";
    showHistory.textContent = "History";
    showHistory.addEventListener("click", async () => {
      fields.historyUser.value = user.username;
      setActiveTab("history");
      await loadHistory();
    });
    const showFeedback = document.createElement("button");
    showFeedback.type = "button";
    showFeedback.textContent = "Feedback";
    showFeedback.addEventListener("click", async () => {
      fields.feedbackUser.value = user.username;
      setActiveTab("feedback");
      await loadFeedback();
    });
    actions.append(showHistory, showFeedback);
  });
  fields.users.appendChild(table);
}

async function deleteLatestHistory() {
  const response = await fetch("/api/history/latest", { method: "DELETE" });
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const data = await response.json();
  await loadHistory();
  showStatus(`Deleted latest history record (${data.deleted_rows ?? 0} removed).`);
}

function clearPerformanceTrend() {
  diagnosticsState.performanceHistory = [];
  renderPerformanceChart();
  showStatus("Performance trend cleared.");
}

function safeHref(url) {
  try {
    const parsed = new URL(url);
    return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
  } catch {
    return null;
  }
}

function sourceLabel(chunk) {
  const meta = chunk.metadata || {};
  const parts = [meta.title, meta.heading_path].filter((part) => typeof part === "string" && part);
  let label = parts.join(" > ") || meta.source || chunk.collection;
  if (meta.page) {
    label += `, page ${meta.page}`;
  }
  if (meta.source === "slack" && meta.updated_at) {
    label += ` (Slack discussion, ${String(meta.updated_at).slice(0, 10)})`;
  }
  return label;
}

function sourceId(turnIndex, n) {
  return `turn-${turnIndex}-source-${n}`;
}

function renderSources(turn, turnIndex) {
  const list = document.createElement("ol");
  list.className = "turn-sources";
  for (const n of turn.citations || []) {
    const chunk = (turn.sources || [])[n - 1];
    if (!chunk) {
      continue;
    }
    const li = document.createElement("li");
    li.value = n;
    li.id = sourceId(turnIndex, n);
    const href = safeHref((chunk.metadata || {}).url || "");
    if (href) {
      const link = document.createElement("a");
      link.href = href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = sourceLabel(chunk);
      li.append(link);
    } else {
      li.textContent = sourceLabel(chunk);
    }
    list.append(li);
  }
  return list.childElementCount ? list : null;
}

// Whether the transcript is scrolled to (near) its end, so new text should
// keep it there; someone reading further up is left where they are.
function transcriptAtEnd() {
  const box = fields.conversation;
  return !box || box.scrollHeight - box.scrollTop - box.clientHeight < 80;
}

function scrollTranscriptToEnd() {
  if (fields.conversation) {
    fields.conversation.scrollTop = fields.conversation.scrollHeight;
  }
}

function renderConversation() {
  const box = fields.conversation;
  if (!box) {
    return;
  }
  box.replaceChildren();
  if (!conversation.length) {
    const empty = document.createElement("p");
    empty.className = "transcript-empty";
    empty.textContent =
      "Ask a question below to start. You can rate every answer, now or later; " +
      "the conversation is forgotten when you reload.";
    box.append(empty);
    return;
  }
  for (const turn of conversation) {
    if (!turn.view) {
      buildTurn(turn);
    }
    box.append(turn.view.user, turn.view.bot);
    updateTurn(turn);
  }
  scrollTranscriptToEnd();
}

// The bot's name from BOT_NAME (GET /api/meta), for its messages and the page.
let botName = "Chat Hacksman";

function messageLabel(text) {
  const label = document.createElement("span");
  label.className = "msg-label";
  label.textContent = text;
  return label;
}

// A turn's two messages: the question, and the answer with its grading form.
function buildTurn(turn) {
  const user = document.createElement("div");
  user.className = "msg msg-user";
  const question = document.createElement("div");
  question.className = "bubble";
  question.textContent = turn.question;
  user.append(messageLabel("You"), question);

  const bot = document.createElement("div");
  bot.className = "msg msg-bot";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  const body = document.createElement("div");
  body.className = "turn-answer";
  const extras = document.createElement("div");
  const grade = buildGrade(turn);
  const debugBox = document.createElement("div");
  bubble.append(body, extras, grade.root, debugBox);
  bot.append(messageLabel(botName), bubble);
  turn.view = { user, bot, body, extras, grade, debug: debugBox, debugDrawn: null };
}

// Redraws a turn's answer, sources, timing and grading form in place.
function updateTurn(turn) {
  const view = turn.view;
  if (!view) {
    return;
  }
  view.bot.classList.toggle("failed", Boolean(turn.failed));
  view.body.replaceChildren();
  if (turn.failed) {
    const text = document.createElement("p");
    text.textContent = turn.answer;
    view.body.append(text);
  } else if (turn.answer) {
    const cited = new Set(turn.citations || []);
    const citeHref = (n) =>
      cited.has(n) && (turn.sources || [])[n - 1] ? `#${sourceId(turn.index, n)}` : null;
    // The finished answer comes numbered 1, 2, 3... in the order of its
    // citations; number them the same way while it is still being written.
    const numbers = new Map();
    const citeNumber = (n) => {
      if (turn.pending && n >= 1 && n <= (turn.sourceCount || 0) && !numbers.has(n)) {
        numbers.set(n, numbers.size + 1);
      }
      return numbers.get(n) ?? n;
    };
    view.body.append(renderMarkdown(turn.answer, { citeHref, citeNumber }));
  } else if (turn.pending) {
    const waiting = document.createElement("p");
    waiting.className = "msg-pending";
    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");
    waiting.append(spinner, turn.status || "Searching…");
    view.body.append(waiting);
  }
  view.extras.replaceChildren();
  const sources = renderSources(turn, turn.index);
  if (sources) {
    view.extras.append(sources);
  }
  const timing = timingSummary(turn.timings);
  if (timing) {
    const line = document.createElement("p");
    line.className = "turn-timing";
    line.textContent = `⏱ ${timing}`;
    view.extras.append(line);
  }
  view.grade.root.hidden = Boolean(turn.pending || turn.failed);
  updateGrade(turn);
  // Drawn once per trace, so an open section stays open while it's read.
  if (view.debugDrawn !== turn.debug) {
    view.debugDrawn = turn.debug;
    view.debug.replaceChildren();
    if (turn.debug) {
      view.debug.append(renderDebugTrace(turn.debug));
    }
  }
}

// An admin's debug trace: one line per step, each opening to its data.
function renderDebugTrace(entries) {
  const root = document.createElement("details");
  root.className = "turn-debug";
  const summary = document.createElement("summary");
  const stages = Array.from(new Set(entries.map((entry) => entry.stage))).join(", ");
  summary.textContent = `Debug trace: ${entries.length} steps (${stages})`;
  root.append(summary);
  const actions = document.createElement("div");
  actions.className = "debug-actions";
  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "secondary";
  copy.textContent = "Copy trace as JSON";
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(JSON.stringify(entries, null, 2));
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Copy failed";
    }
  });
  actions.append(copy);
  root.append(actions);
  for (const entry of entries) {
    const label = document.createDocumentFragment();
    const stage = document.createElement("span");
    stage.className = "debug-stage";
    stage.textContent = `[${entry.stage}] `;
    const at = document.createElement("span");
    at.className = "debug-at";
    at.textContent = `+${Math.round(entry.at_ms ?? 0)}ms `;
    label.append(stage, at, entry.title);
    if (entry.data === null || entry.data === undefined) {
      const line = document.createElement("div");
      line.className = "debug-entry plain";
      line.append(label);
      root.append(line);
      continue;
    }
    const item = document.createElement("details");
    item.className = "debug-entry";
    const head = document.createElement("summary");
    head.append(label);
    const data = document.createElement("pre");
    data.textContent =
      typeof entry.data === "string" ? entry.data : JSON.stringify(entry.data, null, 2);
    item.append(head, data);
    root.append(item);
  }
  return root;
}

function debugWanted() {
  return Boolean(isAdmin && fields.debugMode && fields.debugMode.checked);
}

// Redraws one turn while it streams, keeping the transcript at its end if
// that's where the reader is.
function refreshTurn(turn) {
  const atEnd = transcriptAtEnd();
  updateTurn(turn);
  if (atEnd) {
    scrollTranscriptToEnd();
  }
}

function newGrade() {
  // savedRating and savedText are what the server has, once id is set.
  return { id: null, rating: null, text: "", savedRating: null, savedText: "", saving: false, error: "" };
}

// An answer's grading form: thumbs up or down save at once, with the note.
function buildGrade(turn) {
  const root = document.createElement("div");
  root.className = "grade";
  root.setAttribute("role", "group");
  root.setAttribute("aria-label", "Rate this answer");
  root.hidden = true;

  const thumb = (rating, symbol, title) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = symbol;
    button.title = title;
    button.setAttribute("aria-label", title);
    button.addEventListener("click", () => saveGrade(turn, rating));
    return button;
  };
  const up = thumb("up", "👍", "Good answer");
  const down = thumb("down", "👎", "Bad answer");

  const note = document.createElement("textarea");
  note.rows = 1;
  note.placeholder = "Optional note: what was right or wrong?";
  note.setAttribute("aria-label", "Note about this answer");
  note.addEventListener("input", () => {
    turn.grade.text = note.value;
    updateGrade(turn);
  });

  const save = document.createElement("button");
  save.type = "button";
  save.textContent = "Save note";
  save.addEventListener("click", () => saveGrade(turn, turn.grade.rating));

  const status = document.createElement("span");
  status.className = "grade-status";
  status.setAttribute("aria-live", "polite");

  root.append(up, down, note, save, status);
  return { root, up, down, note, save, status };
}

function updateGrade(turn) {
  const grade = turn.grade;
  const view = turn.view.grade;
  for (const [button, rating] of [
    [view.up, "up"],
    [view.down, "down"],
  ]) {
    button.classList.toggle("selected", grade.rating === rating);
    button.setAttribute("aria-pressed", grade.rating === rating ? "true" : "false");
    button.disabled = grade.saving;
  }
  if (view.note.value !== grade.text) {
    view.note.value = grade.text;
  }
  const changed =
    grade.id === null ||
    grade.rating !== grade.savedRating ||
    grade.text.trim() !== grade.savedText;
  view.save.disabled = grade.saving || !grade.rating || !changed;
  let message = "";
  let saved = false;
  if (grade.saving) {
    message = "Saving…";
  } else if (grade.error) {
    message = grade.error;
  } else if (grade.id !== null && !changed) {
    message = "Saved";
    saved = true;
  } else if (grade.id !== null) {
    message = "Note not saved yet";
  } else if (grade.text.trim()) {
    message = "Choose 👍 or 👎 to save";
  }
  view.status.textContent = message;
  view.status.classList.toggle("saved", saved);
}

// Saves an answer's grade: the first time as new feedback, after that by
// changing the same feedback, so going back to regrade doesn't add a row.
async function saveGrade(turn, rating) {
  const grade = turn.grade;
  if (!rating || grade.saving) {
    return;
  }
  grade.rating = rating;
  grade.saving = true;
  grade.error = "";
  updateGrade(turn);
  const text = grade.text.trim();
  try {
    const response =
      grade.id === null
        ? await fetch("/api/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              rating,
              text,
              history_id: turn.historyId,
              question: turn.question,
              answer: turn.answer,
              provider: "openai",
              model: turn.model,
            }),
          })
        : await fetch(`/api/feedback/${grade.id}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ rating, text }),
          });
    if (!response.ok) {
      throw await errorFromResponse(response);
    }
    const data = await response.json();
    grade.id = data.id;
    grade.savedRating = rating;
    grade.savedText = text;
  } catch (err) {
    grade.error = `Not saved: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    grade.saving = false;
    updateGrade(turn);
  }
  if (!grade.error) {
    loadFeedback().catch(() => {});
    if (isAdmin) {
      loadUsers().catch(() => {});
    }
  }
}

function historyPayload() {
  const turns = [];
  for (const turn of conversation) {
    if (turn.pending || turn.failed || !turn.answer) {
      continue;
    }
    turns.push({ role: "user", content: turn.question });
    turns.push({ role: "assistant", content: turn.answer });
  }
  return turns.slice(-HISTORY_TURNS_SENT);
}

// Reads the newline-delimited JSON events of a streamed /api/chat answer:
// {"type": "delta", "text"}, then {"type": "done", ...the full response}
// or {"type": "error", "detail"}. {"type": "tool", "name", "text"} means the
// model is looking something up: any text so far was a preamble to it and
// is dropped, and the tool's text ("Checking the calendar…") shows instead.
async function readChatStream(response, turn) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let done = null;
  for (;;) {
    const { value, done: finished } = await reader.read();
    if (value) {
      buffer += decoder.decode(value, { stream: true });
    }
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      newline = buffer.indexOf("\n");
      if (!line) {
        continue;
      }
      const event = JSON.parse(line);
      if (event.type === "delta") {
        turn.answer += event.text;
        turn.sourceCount = event.sources;
        refreshTurn(turn);
      } else if (event.type === "tool") {
        turn.answer = "";
        turn.status = event.text || "Looking that up…";
        refreshTurn(turn);
      } else if (event.type === "error") {
        throw chatError(event.detail || "The model failed.", event);
      } else if (event.type === "done") {
        done = event;
      }
    }
    if (finished) {
      break;
    }
  }
  if (!done) {
    throw new Error("The answer stopped before it finished.");
  }
  return done;
}

// An Error that carries the failed chat's timings, when the server sent them.
function chatError(message, body) {
  const err = new Error(message);
  err.timings = body?.timings || null;
  err.timingStats = body?.timing_stats || null;
  err.debug = body?.debug || null;
  return err;
}

async function errorFromResponse(response) {
  const text = await response.text();
  try {
    const body = JSON.parse(text);
    if (typeof body.detail === "string") {
      return chatError(body.detail, body);
    }
  } catch {
    // Not JSON: use the text as it is.
  }
  return new Error(text);
}

// A topic or sidebar question, asked as if typed. While an answer is on its
// way the composer keeps what the user is typing, and nothing is asked.
async function askSuggested(text) {
  if (asking) {
    showStatus("Wait for the answer before asking another question.");
    return;
  }
  fields.question.value = text;
  await askQuestion();
}

async function askQuestion() {
  const question = fields.question.value.trim();
  if (asking) {
    return;
  }
  if (!question) {
    showStatus("Enter a question first.");
    return;
  }
  showStatus(isAdmin ? "Saving settings and searching..." : "Searching...");
  const history = historyPayload();
  const turn = {
    index: conversation.length,
    question,
    answer: "",
    sources: [],
    citations: [],
    pending: true,
    historyId: null,
    model: getCurrentModel(),
    grade: newGrade(),
  };
  conversation.push(turn);
  renderConversation();
  fields.question.value = "";
  resizeComposer();
  setAsking(true);
  try {
    // An admin's chat uses what's in the settings panel; everyone else's
    // uses the saved settings.
    if (isAdmin) {
      await saveSettings();
    }

    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history,
        temporary_chat: fields.temporaryChat.checked,
        stream: true,
        debug: debugWanted(),
      }),
    });
    if (!response.ok) {
      throw await errorFromResponse(response);
    }
    const data = await readChatStream(response, turn);
    turn.pending = false;
    turn.answer = data.answer;
    turn.sources = data.context || [];
    turn.citations = data.citations || [];
    turn.answered = data.answered;
    turn.timings = data.timings || null;
    turn.historyId = data.history_id ?? null;
    turn.model = (data.metrics && data.metrics.model) || turn.model;
    turn.debug = data.debug || null;
    updateTimingStats(data.timing_stats);
    refreshTurn(turn);
    diagnosticsState.rag.lastContextChunks = turn.sources.length;
    diagnosticsState.rag.lastContextCollections = Array.from(
      new Set(turn.sources.map((chunk) => chunk.collection))
    );
    diagnosticsState.rag.lastError = null;
    diagnosticsState.rag.lastAskedAt = isoNow();
    diagnosticsState.rag.temporaryChat = fields.temporaryChat.checked;
    diagnosticsState.performance = {
      totalLatencyMs: data.metrics?.total_latency_ms ?? null,
      ragLatencyMs: data.metrics?.rag_latency_ms ?? null,
      llmLatencyMs: data.metrics?.llm_latency_ms ?? null,
      promptTokens: data.metrics?.prompt_tokens ?? null,
      completionTokens: data.metrics?.completion_tokens ?? null,
      totalTokens: data.metrics?.total_tokens ?? null,
      tokensPerSecond: data.metrics?.tokens_per_second ?? null,
    };
    diagnosticsState.performanceHistory.push({
      totalLatencyMs: diagnosticsState.performance.totalLatencyMs,
      tokensPerSecond: diagnosticsState.performance.tokensPerSecond,
    });
    if (diagnosticsState.performanceHistory.length > PERFORMANCE_HISTORY_LIMIT) {
      diagnosticsState.performanceHistory = diagnosticsState.performanceHistory.slice(-PERFORMANCE_HISTORY_LIMIT);
    }
    renderDiagnostics();
    renderMetrics();
    renderPerformanceChart();
    showStatus(
      `Done. Sources: ${turn.sources.length}, cited: ${turn.citations.length}. First token: ${data.metrics?.first_token_ms ?? "n/a"} ms, total: ${data.metrics?.total_latency_ms ?? "n/a"} ms${fields.temporaryChat.checked ? " (temporary, not saved)" : ""}`
    );
    await loadHistory();
    await loadFeedback();
    if (isAdmin) {
      await loadUsers();
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    turn.pending = false;
    // Failed turns are shown but not sent back as history.
    turn.failed = true;
    turn.answer = `Request failed: ${message}`;
    turn.timings = err?.timings || null;
    turn.debug = err?.debug || null;
    updateTimingStats(err?.timingStats);
    refreshTurn(turn);
    diagnosticsState.rag.lastError = message;
    diagnosticsState.rag.lastAskedAt = isoNow();
    renderDiagnostics();
    showStatus("Chat request failed.");
  } finally {
    setAsking(false);
  }
}

function setAsking(value) {
  asking = value;
  if (fields.ask) {
    fields.ask.disabled = value;
  }
}

// The question box grows with what's typed, up to its CSS max-height.
function resizeComposer() {
  const box = fields.question;
  if (!box) {
    return;
  }
  box.style.height = "auto";
  box.style.height = `${box.scrollHeight}px`;
}

bindClick("save-settings", async () => {
  try {
    await saveSettings();
    showStatus("Settings saved.");
  } catch (err) {
    showStatus(err instanceof Error ? err.message : String(err));
  }
});

if (fields.composer) {
  fields.composer.addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      await askQuestion();
    } catch (err) {
      showStatus(err instanceof Error ? err.message : String(err));
    }
  });
}

bindClick("refresh-topics", async () => {
  showStatus("Refreshing topics...");
  await loadTopics();
  showStatus("Topics refreshed.");
});

bindClick("copy-diagnostics", async () => {
  try {
    await copyDiagnostics();
  } catch (err) {
    showStatus(`Copy failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("clear-history", async () => {
  try {
    await clearHistory(false);
  } catch (err) {
    showStatus(`Clear history failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("clear-all-history", async () => {
  try {
    await clearHistory(true);
  } catch (err) {
    showStatus(`Clear history failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("drop-admin", async () => {
  if (
    !window.confirm(
      "Drop your admin privileges until you sign out? You'll see the app as a member does.",
    )
  ) {
    return;
  }
  try {
    const response = await fetch("/api/admin/drop", { method: "POST" });
    if (!response.ok) {
      throw new Error(await response.text());
    }
    // Start over as a member: the page forgets the admin's settings and lists.
    window.location.reload();
  } catch (err) {
    showStatus(`Drop admin failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("refresh-users", async () => {
  try {
    await loadUsers();
  } catch (err) {
    showStatus(`Refresh users failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

if (fields.historyUser) {
  fields.historyUser.addEventListener("change", () => {
    loadHistory().catch((err) => showStatus(`History load failed: ${err.message}`));
  });
}
if (fields.feedbackUser) {
  fields.feedbackUser.addEventListener("change", () => {
    loadFeedback().catch((err) => showStatus(`Feedback load failed: ${err.message}`));
  });
}

bindClick("delete-latest-history", async () => {
  try {
    await deleteLatestHistory();
  } catch (err) {
    showStatus(`Delete latest failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("reset-timing-averages", async () => {
  try {
    await resetTimingStats();
  } catch (err) {
    showStatus(`Reset timing averages failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

bindClick("clear-performance-trend", () => {
  clearPerformanceTrend();
});

bindClick("refresh-feedback", async () => {
  try {
    await loadFeedback();
    showStatus("Feedback list refreshed.");
  } catch (err) {
    showStatus(`Refresh feedback failed: ${err instanceof Error ? err.message : String(err)}`);
  }
});

if (fields.refreshModels) {
  fields.refreshModels.addEventListener("click", async () => {
    try {
      showStatus("Refreshing model list...");
      await loadAvailableModels();
    } catch (err) {
      showStatus(`Refresh models failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  });
}
bindClick("new-conversation", () => {
  if (asking) {
    showStatus("Wait for the answer before starting a new conversation.");
    return;
  }
  conversation = [];
  renderConversation();
  showStatus("New conversation started.");
  fields.question?.focus();
});
if (fields.debugMode) {
  fields.debugMode.checked = localStorage.getItem(DEBUG_KEY) === "1";
  fields.debugMode.addEventListener("change", () => {
    localStorage.setItem(DEBUG_KEY, fields.debugMode.checked ? "1" : "0");
  });
}

if (fields.temporaryChat) {
  fields.temporaryChat.addEventListener("change", () => {
    diagnosticsState.rag.temporaryChat = fields.temporaryChat.checked;
    renderDiagnostics();
  });
}
if (fields.question) {
  fields.question.addEventListener("input", resizeComposer);
  fields.question.addEventListener("keydown", async (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) {
      return;
    }
    event.preventDefault();
    try {
      await askQuestion();
    } catch (err) {
      showStatus(err instanceof Error ? err.message : String(err));
    }
  });
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) {
      throw new Error(await response.text());
    }
    diagnosticsState.health.status = "ok";
    diagnosticsState.health.error = null;
  } catch (err) {
    diagnosticsState.health.status = "error";
    diagnosticsState.health.error = err instanceof Error ? err.message : String(err);
  }
  diagnosticsState.health.checkedAt = isoNow();
  renderDiagnostics();
}

async function loadMeta() {
  try {
    const response = await fetch("/api/meta");
    if (!response.ok) {
      throw new Error(await response.text());
    }
    const meta = await response.json();
    const appName = meta.app_name || botName;
    if (appName !== botName) {
      botName = appName;
      document.title = appName;
      const brand = document.querySelector(".navbar .brand");
      if (brand) {
        brand.textContent = appName;
      }
      document.querySelectorAll(".msg-bot > .msg-label").forEach((label) => {
        label.textContent = appName;
      });
    }
    const version = meta.version || "unknown";
    const repoUrl = meta.repo_url || "";
    if (!fields.footerMeta) {
      return;
    }
    if (repoUrl) {
      const link = document.createElement("a");
      link.href = repoUrl;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "GitHub";
      fields.footerMeta.replaceChildren(`${appName} v${version} - `, link);
    } else {
      fields.footerMeta.textContent = `${appName} v${version}`;
    }
  } catch (err) {
    if (fields.footerMeta) {
      fields.footerMeta.textContent = botName;
    }
    showStatus(`Meta load failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function loadWhoAmI() {
  try {
    const response = await fetch("/api/whoami");
    if (!response.ok) {
      return;
    }
    const who = await response.json();
    isAdmin = Boolean(who.is_admin);
    applyRole();
    const status = el("login-status");
    const user = el("login-user");
    if (status && user && who.username) {
      user.textContent = who.username;
      status.hidden = false;
    }
    const logoutForm = el("logout-form");
    if (logoutForm) {
      logoutForm.hidden = !who.login_required;
    }
    // Dropping admin lasts for this login session, so it needs one.
    const dropAdmin = el("drop-admin");
    if (dropAdmin) {
      dropAdmin.hidden = !(isAdmin && who.login_required);
    }
    const dropped = el("admin-dropped");
    if (dropped) {
      dropped.hidden = !who.admin_dropped;
    }
  } catch (err) {
    showStatus(`Login status unavailable: ${err instanceof Error ? err.message : String(err)}`);
  }
}

function bindClick(id, handler) {
  const node = el(id);
  if (!node) {
    return;
  }
  node.addEventListener("click", handler);
}

function bindTabNavigation() {
  const tabButtons = Array.from(document.querySelectorAll("[data-tab-target]"));
  tabButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const target = button.dataset.tabTarget;
      if (target) {
        setActiveTab(target);
      }
    });
  });
}

// --- The sidebar -----------------------------------------------------------
// Everyone sees it; admins edit it in the settings panel. The server cleans
// its HTML to an allowlist (chat_hacksman/sidebar.py) before saving it, so
// it goes in with innerHTML.

function renderSidebar(data) {
  const body = el("sidebar-body");
  const buttons = el("sidebar-question-buttons");
  const heading = el("sidebar-questions-heading");
  if (!body || !buttons) {
    return;
  }
  body.innerHTML = data.html || "";
  body.querySelectorAll("a[href]").forEach((link) => {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
  });
  buttons.innerHTML = "";
  const questions = data.questions || [];
  questions.forEach((text) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.addEventListener("click", () => {
      setActiveTab("chat");
      return askSuggested(text);
    });
    buttons.appendChild(button);
  });
  if (heading) {
    heading.hidden = questions.length === 0;
  }
}

function fillSidebarEditor(data) {
  const editor = el("sidebar-editor");
  const questions = el("sidebar-questions");
  const saved = el("sidebar-saved");
  if (!editor || !questions) {
    return;
  }
  editor.innerHTML = data.html || "";
  questions.value = (data.questions || []).join("\n");
  if (saved) {
    saved.textContent = data.is_default
      ? "Showing the default text."
      : `Saved ${formatWhen(data.updated_at)}${data.updated_by ? ` by ${data.updated_by}` : ""}.`;
  }
}

async function loadSidebar() {
  const response = await fetch("/api/sidebar");
  if (!response.ok) {
    throw new Error(await response.text());
  }
  const data = await response.json();
  renderSidebar(data);
  if (isAdmin) {
    fillSidebarEditor(data);
  }
}

async function sendSidebar(method) {
  const options = { method };
  if (method === "PUT") {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify({
      html: el("sidebar-editor").innerHTML,
      questions: el("sidebar-questions")
        .value.split("\n")
        .map((line) => line.trim())
        .filter(Boolean),
    });
  }
  const response = await fetch("/api/sidebar", options);
  if (!response.ok) {
    throw await errorFromResponse(response);
  }
  const data = await response.json();
  renderSidebar(data);
  fillSidebarEditor(data);
  return data;
}

// The editor's toolbar: the browser's own editing commands on the
// contenteditable box. Clicking a button mustn't take the selection away.
function bindSidebarEditor() {
  const editor = el("sidebar-editor");
  if (!editor) {
    return;
  }
  // Enter starts a new paragraph (<p>) instead of the browser's default <div>.
  document.execCommand("defaultParagraphSeparator", false, "p");
  document.querySelectorAll(".rich-toolbar button[data-command]").forEach((button) => {
    button.addEventListener("mousedown", (event) => event.preventDefault());
    button.addEventListener("click", () => {
      editor.focus();
      const command = button.dataset.command;
      if (command === "createLink") {
        const url = window.prompt("Link to (https://...)", "https://");
        if (url && url !== "https://") {
          document.execCommand("createLink", false, url.trim());
        }
        return;
      }
      if (command === "formatBlock") {
        document.execCommand("formatBlock", false, `<${button.dataset.value}>`);
        return;
      }
      document.execCommand(command, false);
    });
  });
  // Paste plain text: formatting from elsewhere is mostly what gets removed.
  editor.addEventListener("paste", (event) => {
    const text = event.clipboardData?.getData("text/plain");
    if (text !== undefined) {
      event.preventDefault();
      document.execCommand("insertText", false, text);
    }
  });
  el("save-sidebar")?.addEventListener("click", async () => {
    try {
      await sendSidebar("PUT");
      showStatus("Sidebar saved.");
    } catch (err) {
      showStatus(`Sidebar save failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  });
  el("reset-sidebar")?.addEventListener("click", async () => {
    if (!window.confirm("Put the sidebar back to the default text and questions?")) {
      return;
    }
    try {
      await sendSidebar("DELETE");
      showStatus("Sidebar reset to the default.");
    } catch (err) {
      showStatus(`Sidebar reset failed: ${err instanceof Error ? err.message : String(err)}`);
    }
  });
}

async function bootstrap() {
  bindTabNavigation();
  setActiveTab("chat");
  initHelpTips();
  bindSidebarEditor();
  renderConversation();
  renderDiagnostics();
  renderMetrics();
  renderPerformanceChart();
  renderTimingAverages();
  await loadMeta();
  await loadWhoAmI();
  await checkHealth();
  try {
    await loadLlmStatus();
  } catch (err) {
    showStatus(`LLM server status unavailable: ${err instanceof Error ? err.message : String(err)}`);
  }
  if (isAdmin) {
    await loadRagCollections();
    await loadSettings();
    await loadUsers();
  }
  try {
    await loadSidebar();
  } catch (err) {
    showStatus(`Sidebar unavailable: ${err instanceof Error ? err.message : String(err)}`);
  }
  await loadTopics();
  await loadHistory();
  await loadFeedback();
  await loadTimingStats();
  showStatus("");
}

bootstrap().catch((err) => {
  showStatus(`Startup failed: ${err.message}`);
});
