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

function addMessage(text, cls, meta = "") {
  const row = document.createElement("div");
  row.className = `msg ${cls}`;
  row.innerHTML = `<div>${text}</div>${meta ? `<div class='meta'>${meta}</div>` : ""}`;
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
