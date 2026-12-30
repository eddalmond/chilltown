// ChillTown board — vanilla JS, no build step, polls every 2s.

const STATES = ["inbox", "processing", "done", "failed"];
let jobs = [];
let detailId = null;
let openDetail = null;

async function api(path, opts = {}) {
  const res = await fetch("/api" + path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${res.status}`);
  }
  return res.json();
}

function age(ts) {
  if (!ts) return "";
  const s = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  if (s < 86400) return `${Math.floor(s / 3600)}h`;
  return `${Math.floor(s / 86400)}d`;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function card(job) {
  const c = el("div", "card");
  c.dataset.state = job.state;
  c.dataset.id = job.id;
  const isAgent = (job.kind || "prompt") === "agent";
  if (isAgent) c.classList.add("agent");

  const titleRow = el("div", "title");
  if (isAgent) titleRow.append(el("span", "badge", "agent"));
  titleRow.append(document.createTextNode(job.title || `#${job.id}`));
  c.append(titleRow);

  const meta = el("div", "meta");
  meta.append(el("span", "", `#${job.id}`));
  meta.append(el("span", "", age(job.created_at) + " ago"));
  if (isAgent && job.workdir) {
    const parts = job.workdir.split("/");
    meta.append(el("span", "", parts[parts.length - 1] || job.workdir));
  }
  if (job.state === "done" && job.tok_per_sec) {
    meta.append(el("span", "", `${job.tok_per_sec} tok/s`));
  }
  if (job.state === "processing" && job.gen_tokens) {
    meta.append(el("span", "", isAgent ? `${job.gen_tokens} steps` : `${job.gen_tokens} tok`));
  }
  if (!isAgent && job.max_tokens) meta.append(el("span", "", `≤${job.max_tokens} tok`));
  c.append(meta);

  if (job.state === "processing") {
    const snip = el("div", "snippet",
      (job.partial || "").slice(-400) || "thinking…");
    c.append(snip);
    const p = el("div", "progress");
    p.append(el("i"));
    c.append(p);
  } else if (job.state === "done" && job.output) {
    c.append(el("div", "snippet", job.output.slice(0, 220)));
  } else if (job.state === "failed" && job.error) {
    c.append(el("div", "snippet err", job.error.slice(0, 200)));
  }

  c.addEventListener("click", () => showDetail(job.id));
  return c;
}

function render() {
  for (const s of STATES) {
    const col = document.getElementById("col-" + s);
    col.innerHTML = "";
    const list = jobs.filter((j) => j.state === s);
    document.getElementById("count-" + s).textContent = list.length;
    for (const j of list) col.append(card(j));
  }
}

async function refresh() {
  try {
    const data = await api("/jobs?limit=200");
    jobs = data.jobs;
    render();
  } catch (e) {
    console.error(e);
  }
  const status = await api("/status").catch(() => null);
  if (status) {
    document.getElementById("stats").textContent =
      `${status.backend} · ${status.model}`;
  }
}

async function showDetail(id) {
  const job = await api(`/jobs/${id}`);
  detailId = id;
  document.getElementById("detail-title").textContent = job.title || `#${job.id}`;
  document.getElementById("detail-prompt").textContent = job.prompt;
  document.getElementById("detail-output").textContent =
    job.state === "processing" ? (job.partial || "…") :
    job.state === "failed" ? (job.output || job.partial || "(no output)") :
    (job.output || "");
  document.getElementById("detail-error").textContent = job.error || "";

  const isAgent = (job.kind || "prompt") === "agent";
  document.getElementById("detail-output-label").textContent =
    isAgent ? "Summary" : "Answer";

  const diffWrap = document.getElementById("detail-diff-wrap");
  const diffEl = document.getElementById("detail-diff");
  if (isAgent && job.diff) {
    diffWrap.hidden = false;
    diffEl.textContent = job.diff;
  } else if (isAgent && job.state === "done" && !job.diff) {
    diffWrap.hidden = false;
    diffEl.textContent = "(no changes)";
  } else {
    diffWrap.hidden = true;
  }

  const meta = [];
  meta.push(`#${job.id}`, job.state, age(job.created_at) + " ago");
  if (isAgent) {
    meta.push("agent");
    if (job.workdir) meta.push(job.workdir);
    if (job.scratch) meta.push(`scratch: ${job.scratch}`);
  }
  if (job.tok_per_sec) meta.push(`${job.tok_per_sec} tok/s`);
  if (job.gen_tokens) meta.push(`${job.gen_tokens} tokens`);
  if (job.prompt_tokens) meta.push(`${job.prompt_tokens} prompt tokens`);
  if (job.model) meta.push(job.model);
  document.getElementById("detail-meta").textContent = meta.join(" · ");

  const actions = document.getElementById("detail-actions");
  actions.innerHTML = "";
  if (job.state === "failed") {
    const r = el("button", "", "Retry");
    r.onclick = async () => {
      await api(`/jobs/${id}/retry`, { method: "POST" });
      await refresh();
      await showDetail(id);
    };
    actions.append(r);
  }
  if (job.state === "inbox") {
    const c = el("button", "ghost", "Cancel");
    c.onclick = async () => {
      await api(`/jobs/${id}/cancel`, { method: "POST" });
      await refresh();
      await showDetail(id);
    };
    actions.append(c);
  }
  const d = el("button", "ghost", "Delete");
  d.onclick = async () => {
    if (!confirm("Delete this job?")) return;
    await api(`/jobs/${id}`, { method: "DELETE" });
    document.getElementById("detail").close();
    detailId = null;
    refresh();
  };
  actions.append(d);

  document.getElementById("detail").showModal();
}

document.getElementById("detail-close").onclick = () => {
  document.getElementById("detail").close();
  detailId = null;
};

document.getElementById("kind").addEventListener("change", (e) => {
  const workdir = document.getElementById("workdir");
  workdir.hidden = e.target.value !== "agent";
  if (!workdir.hidden) workdir.focus();
});

document.getElementById("new-job").addEventListener("submit", async (e) => {
  e.preventDefault();
  const prompt = document.getElementById("prompt").value.trim();
  const title = document.getElementById("title").value.trim();
  const kind = document.getElementById("kind").value;
  const workdir = document.getElementById("workdir").value.trim();
  if (!prompt) return;
  if (kind === "agent" && !workdir) {
    alert("Agent jobs need a working directory.");
    return;
  }
  try {
    const body = { prompt, title, kind };
    if (kind === "agent") body.workdir = workdir;
    await api("/jobs", {
      method: "POST",
      body: JSON.stringify(body),
    });
    document.getElementById("prompt").value = "";
    document.getElementById("title").value = "";
    document.getElementById("workdir").value = "";
    await refresh();
  } catch (err) {
    alert("Couldn't queue it: " + err.message);
  }
});

// Poll: refresh the board; if a card's detail is open, refresh that too.
setInterval(async () => {
  await refresh();
  if (detailId != null) {
    try {
      const job = await api(`/jobs/${detailId}`);
      document.getElementById("detail-output").textContent =
        job.state === "processing" ? (job.partial || "…") : (job.output || job.error || "");
    } catch {}
  }
}, 2000);

refresh();
