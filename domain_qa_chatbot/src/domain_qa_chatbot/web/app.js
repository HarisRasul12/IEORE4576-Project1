let sessionId = null;
let pending = false;
let thinkingEl = null;

const chatEl = document.getElementById("chat");
const formEl = document.getElementById("f");
const inputEl = document.getElementById("q");
const sendEl = document.getElementById("send");
const statusEl = document.getElementById("status");

function setPendingState(isPending) {
  pending = isPending;
  inputEl.disabled = isPending;
  sendEl.disabled = isPending;
  statusEl.innerHTML = isPending
    ? "<span class='dot'></span><span>Thinking...</span>"
    : "<span class='dot'></span><span>Ready</span>";
}

function parseListValue(raw) {
  const text = (raw || "").trim();
  if (!text || text === "[]" || text.toLowerCase() === "none") {
    return [];
  }
  if (text.startsWith("[") && text.endsWith("]")) {
    const inside = text.slice(1, -1).trim();
    if (!inside) {
      return [];
    }
    return inside
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
  }
  return text
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

function toHumanLabel(text) {
  return String(text || "")
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractField(rawText, keyPattern) {
  const re = new RegExp(
    `(?:^|\\n)\\s*(?:[-*]\\s*)?(?:\\*\\*)?${keyPattern}(?:\\*\\*)?\\s*:\\s*(.+?)(?=\\n\\s*(?:[-*]\\s*)?(?:\\*\\*)?[a-zA-Z_ ]+(?:\\*\\*)?\\s*:|$)`,
    "is"
  );
  const m = rawText.match(re);
  if (!m) {
    return "";
  }
  return m[1].trim();
}

function parseDecisionBlock(text) {
  const rawText = String(text || "");
  const status = extractField(rawText, "status");
  const passedRaw = extractField(rawText, "passed_rules");
  const failedRaw = extractField(rawText, "failed_rules");
  const missingRaw = extractField(rawText, "missing_inputs");
  const evalRaw =
    extractField(rawText, "effective_evaluation_point used") ||
    extractField(rawText, "effective_evaluation_point");

  const firstKey = rawText.search(
    /(?:^|\n)\s*(?:[-*]\s*)?(?:\*\*)?(status|passed_rules|failed_rules|missing_inputs|effective_evaluation_point(?: used)?)(?:\*\*)?\s*:/i
  );
  const summary = firstKey > 0 ? rawText.slice(0, firstKey).trim() : "";

  const result = {
    summary: summary ? [summary] : [],
    status: status,
    passedRules: parseListValue(passedRaw),
    failedRules: parseListValue(failedRaw),
    missingInputs: parseListValue(missingRaw),
    evaluationPoint: evalRaw,
  };

  const hasDecisionShape =
    Boolean(result.status) &&
    (passedRaw !== "" || failedRaw !== "" || missingRaw !== "" || evalRaw !== "");
  return hasDecisionShape ? result : null;
}

function buildList(items, emptyText) {
  const ul = document.createElement("ul");
  ul.className = "decision-list";
  if (!items || items.length === 0) {
    const li = document.createElement("li");
    li.textContent = emptyText;
    ul.appendChild(li);
    return ul;
  }
  for (const item of items) {
    const li = document.createElement("li");
    li.textContent = toHumanLabel(item);
    ul.appendChild(li);
  }
  return ul;
}

function renderDecisionCard(parsed) {
  const wrap = document.createElement("div");
  wrap.className = "decision-card";

  if (parsed.summary.length) {
    const summary = document.createElement("div");
    summary.className = "decision-section";
    const title = document.createElement("div");
    title.className = "decision-title";
    title.textContent = "Decision Summary";
    const body = document.createElement("p");
    body.className = "decision-text";
    body.textContent = parsed.summary.join(" ");
    summary.appendChild(title);
    summary.appendChild(body);
    wrap.appendChild(summary);
  }

  const top = document.createElement("div");
  top.className = "decision-section";
  const topTitle = document.createElement("div");
  topTitle.className = "decision-title";
  topTitle.textContent = "Outcome";
  const status = document.createElement("p");
  status.className = "decision-text";
  status.textContent = `Status: ${toHumanLabel(parsed.status) || "N/A"}`;
  const evalPoint = document.createElement("p");
  evalPoint.className = "decision-text";
  evalPoint.textContent = `Evaluation Point: ${parsed.evaluationPoint || "Not specified"}`;
  top.appendChild(topTitle);
  top.appendChild(status);
  top.appendChild(evalPoint);
  wrap.appendChild(top);

  const rules = document.createElement("div");
  rules.className = "decision-section";
  const rulesTitle = document.createElement("div");
  rulesTitle.className = "decision-title";
  rulesTitle.textContent = "Rule Assessment";
  const passedLabel = document.createElement("div");
  passedLabel.className = "decision-subtitle";
  passedLabel.textContent = "Passed Rules";
  const failedLabel = document.createElement("div");
  failedLabel.className = "decision-subtitle";
  failedLabel.textContent = "Failed Rules";
  rules.appendChild(rulesTitle);
  rules.appendChild(passedLabel);
  rules.appendChild(buildList(parsed.passedRules, "None"));
  rules.appendChild(failedLabel);
  rules.appendChild(buildList(parsed.failedRules, "None"));
  wrap.appendChild(rules);

  const missing = document.createElement("div");
  missing.className = "decision-section";
  const missingTitle = document.createElement("div");
  missingTitle.className = "decision-title";
  missingTitle.textContent = "Missing Inputs";
  missing.appendChild(missingTitle);
  missing.appendChild(buildList(parsed.missingInputs, "None"));
  wrap.appendChild(missing);

  return wrap;
}

function addMessage(text, cls, meta = "") {
  const row = document.createElement("div");
  row.className = `msg ${cls}`;

  const body = document.createElement("div");
  const parsed = cls === "a" ? parseDecisionBlock(text) : null;
  if (parsed) {
    body.appendChild(renderDecisionCard(parsed));
  } else {
    body.textContent = text;
  }
  row.appendChild(body);

  if (meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "meta";
    metaEl.textContent = meta;
    row.appendChild(metaEl);
  }

  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  return row;
}

function addThinkingMessage() {
  const row = document.createElement("div");
  row.className = "msg thinking";
  row.innerHTML = "Analyzing methodology context<span class='pulse'><span></span><span></span><span></span></span>";
  chatEl.appendChild(row);
  chatEl.scrollTop = chatEl.scrollHeight;
  thinkingEl = row;
}

function clearThinkingMessage() {
  if (thinkingEl) {
    thinkingEl.remove();
    thinkingEl = null;
  }
}

formEl.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (pending) {
    return;
  }

  const message = inputEl.value.trim();
  if (!message) {
    return;
  }

  addMessage(message, "u");
  inputEl.value = "";
  setPendingState(true);
  addThinkingMessage();

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Request failed: ${res.status}`);
    }

    sessionId = data.session_id;
    const cites = (data.citations || []).map((c) => `${c.chunk_id} (${c.score})`).join(", ");
    addMessage(data.answer, "a", `${data.mode}${cites ? " | " + cites : ""}`);
  } catch (err) {
    addMessage(`Request error: ${err.message}`, "a", "error");
  } finally {
    clearThinkingMessage();
    setPendingState(false);
    inputEl.focus();
  }
});
