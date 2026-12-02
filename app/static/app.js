// Private RAG front end. Plain JavaScript, no libraries, nothing loaded from outside.
// Text from answers and documents is always inserted as text, never as HTML.
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const NUMBER = /\d+(?:[.,]\d+)*/g;
  const state = { csrf: null, selected: null, busy: false, minConfidence: 60, noticeTimer: null };

  // ------------------------------------------------------------ small helpers

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function icon(name) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("class", "icon");
    svg.setAttribute("aria-hidden", "true");
    const use = document.createElementNS(SVG_NS, "use");
    use.setAttribute("href", "#i-" + name);
    svg.appendChild(use);
    return svg;
  }

  function notify(message) {
    const box = $("notice");
    box.textContent = message;
    box.hidden = false;
    clearTimeout(state.noticeTimer);
    state.noticeTimer = setTimeout(() => { box.hidden = true; }, 5000);
  }

  function fileUrl(name) {
    return "/documents/file?name=" + encodeURIComponent(name);
  }

  // Every request goes through here: it adds the CSRF token to anything that
  // changes data and sends the user back to sign-in when the session has ended.
  async function api(path, options = {}) {
    const method = (options.method || "GET").toUpperCase();
    const headers = new Headers(options.headers || {});
    let body = options.body;
    if (options.json !== undefined) {
      headers.set("Content-Type", "application/json");
      body = JSON.stringify(options.json);
    }
    if (method !== "GET" && state.csrf) headers.set("X-CSRF-Token", state.csrf);
    const response = await fetch(path, { method, headers, body, credentials: "same-origin" });
    if (response.status === 401 && !path.startsWith("/auth/")) {
      showSignIn("Your session ended. Sign in again.");
      throw new Error("Your session ended. Sign in again.");
    }
    return response;
  }

  async function readJson(response) {
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").";
      throw new Error(detail);
    }
    return data;
  }

  // ------------------------------------------------------------ sign in and out

  function showSignIn(message) {
    state.csrf = null;
    $("app").hidden = true;
    $("setup").hidden = true;
    $("signin").hidden = false;
    $("signin-form").hidden = false;
    $("signin-error").textContent = message || "";
    $("password").value = "";
    $("password").focus();
  }

  function showSetup() {
    $("app").hidden = true;
    $("signin").hidden = false;
    $("signin-form").hidden = true;
    $("setup").hidden = false;
  }

  function showApp() {
    $("signin").hidden = true;
    $("app").hidden = false;
    refreshStatus();
    refreshDocuments();
    $("question").focus();
  }

  async function boot() {
    try {
      const status = await readJson(await fetch("/auth/status", { credentials: "same-origin" }));
      if (!status.password_set) showSetup();
      else if (status.authenticated) { state.csrf = status.csrf_token; showApp(); }
      else showSignIn();
    } catch (error) {
      showSignIn("The server is not responding. Is it still running?");
    }
  }

  $("signin-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("signin-button");
    button.disabled = true;
    $("signin-error").textContent = "";
    try {
      const data = await readJson(await api("/auth/login", { method: "POST", json: { password: $("password").value } }));
      state.csrf = data.csrf_token;
      $("password").value = "";
      showApp();
    } catch (error) {
      $("signin-error").textContent = error.message;
      $("password").select();
    } finally {
      button.disabled = false;
    }
  });

  $("setup-retry").addEventListener("click", boot);

  $("signout").addEventListener("click", async () => {
    try { await api("/auth/logout", { method: "POST" }); } catch (error) { /* already signed out */ }
    $("thread").querySelectorAll(".entry").forEach((entry) => entry.remove());
    $("welcome").hidden = false;
    renderSources(null);
    showSignIn();
  });

  // ------------------------------------------------------------ status pills

  function setPill(id, ok, text) {
    const pill = $(id);
    pill.textContent = text;
    pill.className = "pill " + (ok ? "ok" : "bad");
  }

  async function refreshStatus() {
    try {
      const health = await readJson(await api("/health"));
      state.minConfidence = health.ocr_min_confidence;
      setPill("pill-model", health.llm_status === "ok", health.llm_status === "ok" ? health.llm_model + " ready" : health.llm_detail);
      setPill("pill-ocr", health.ocr_status === "ok", health.ocr_status === "ok" ? "Image reading on" : "Image reading off: install Tesseract");
    } catch (error) {
      setPill("pill-model", false, error.message);
    }
  }

  // ------------------------------------------------------------ documents

  function describeDocument(doc) {
    if (!doc.indexed) return { text: "Could not be read. " + doc.error, warn: true };
    if (doc.chunks === 0) return { text: "No readable text found", warn: true };
    const passages = doc.chunks === 1 ? "1 passage" : doc.chunks + " passages";
    if (!doc.ocr) return { text: passages, warn: false };
    const confidence = Math.round(doc.ocr_confidence);
    const low = doc.ocr_confidence < state.minConfidence;
    return { text: passages + ", read from image at " + confidence + "% confidence" + (low ? " (low)" : ""), warn: low };
  }

  // Loads the document list. Returns it, or null when it could not be loaded.
  async function refreshDocuments() {
    let documents;
    try {
      documents = await readJson(await api("/documents"));
      if (!Array.isArray(documents)) throw new Error("The server sent an unexpected reply.");
    } catch (error) {
      setUploadStatus("The document list could not be loaded. " + error.message, true);
      return null;
    }
    const list = $("doc-list");
    list.replaceChildren();
    for (const doc of documents) {
      const row = el("li", "doc");
      row.appendChild(icon(doc.kind || "text"));
      const main = el("div", "doc-main");
      const name = el("a", "doc-name", doc.name);
      name.href = fileUrl(doc.name);
      name.target = "_blank";
      name.rel = "noopener";
      const about = describeDocument(doc);
      main.append(name, el("span", "doc-meta" + (about.warn ? " is-warn" : ""), about.text));
      row.appendChild(main);
      if (doc.indexed && doc.chunks > 0) {
        const read = el("button", "icon-button");
        read.type = "button";
        read.title = "Show the text";
        read.setAttribute("aria-label", "Show the text of " + doc.name);
        read.appendChild(icon("eye"));
        read.addEventListener("click", () => {
          if (state.busy) notify("Wait for the current answer to finish.");
          else ask("Show the text of " + doc.name);
        });
        row.appendChild(read);
      }
      const remove = el("button", "icon-button remove");
      remove.type = "button";
      remove.title = "Remove";
      remove.setAttribute("aria-label", "Remove " + doc.name);
      remove.appendChild(icon("trash"));
      remove.addEventListener("click", () => removeDocument(doc.name));
      row.appendChild(remove);
      list.appendChild(row);
    }
    $("doc-count").textContent = documents.length ? String(documents.length) : "";
    $("doc-empty").hidden = documents.length > 0;
    return documents;
  }

  async function removeDocument(name) {
    if (!window.confirm('Remove "' + name + '"? The file is deleted from the data folder.')) return;
    try {
      await readJson(await api("/documents?name=" + encodeURIComponent(name), { method: "DELETE" }));
    } catch (error) {
      setUploadStatus(name + " could not be removed. " + error.message, true);
      return;
    }
    if (await refreshDocuments()) setUploadStatus("Removed " + name + ".");
  }

  function setUploadStatus(text, isError) {
    const status = $("upload-status");
    status.textContent = text;
    status.classList.toggle("is-error", Boolean(isError));
  }

  async function uploadFiles(files) {
    const problems = [];
    const saved = [];
    for (const file of files) {
      setUploadStatus("Reading " + file.name + " ...");
      const form = new FormData();
      form.append("file", file);
      try {
        const result = await readJson(await api("/upload", { method: "POST", body: form }));
        if (result.skipped.length) problems.push(result.skipped[0]);
        else saved.push(result.file || file.name);
      } catch (error) {
        problems.push(file.name + ": " + error.message);
      }
    }
    $("file-input").value = "";
    refreshStatus();
    const documents = await refreshDocuments();
    if (!documents) return; // the status line already says why

    // Report what was actually read from each file, so a blank result is never silent.
    const added = [];
    for (const name of saved) {
      const doc = documents.find((item) => item.name === name);
      if (!doc) {
        problems.push(name + " was saved but is not in the index. Choose Rescan the data folder.");
        continue;
      }
      const about = describeDocument(doc);
      if (!about.warn) added.push(name + ": " + about.text);
      else if (doc.indexed && doc.chunks > 0) problems.push(name + ": " + about.text + ". Check answers that cite it against the picture.");
      else problems.push(name + ": " + about.text + ".");
    }
    if (problems.length) setUploadStatus(problems.join(" "), true);
    else if (added.length === 1) setUploadStatus("Added " + added[0] + ".");
    else setUploadStatus("Added " + added.length + " files.");
  }

  $("file-input").addEventListener("change", (event) => {
    if (event.target.files.length) uploadFiles(Array.from(event.target.files));
  });

  const dropzone = $("dropzone");
  for (const type of ["dragenter", "dragover"]) {
    dropzone.addEventListener(type, (event) => { event.preventDefault(); dropzone.classList.add("is-over"); });
  }
  for (const type of ["dragleave", "drop"]) {
    dropzone.addEventListener(type, (event) => { event.preventDefault(); dropzone.classList.remove("is-over"); });
  }
  dropzone.addEventListener("drop", (event) => {
    if (event.dataTransfer.files.length) uploadFiles(Array.from(event.dataTransfer.files));
  });

  $("rescan").addEventListener("click", async () => {
    setUploadStatus("Checking the data folder ...");
    try {
      const result = await readJson(await api("/ingest", { method: "POST" }));
      setUploadStatus(result.mode === "up_to_date" ? "Everything is already indexed." : "Indexed " + result.files_indexed + " file(s).");
    } catch (error) {
      setUploadStatus(error.message, true);
    }
    refreshDocuments();
  });

  // ------------------------------------------------------------ sources panel

  function numbersIn(text) {
    return new Set((text.match(NUMBER) || []).map((n) => n.replace(/,/g, "")));
  }

  // Source text with the figures that the answer uses wrapped in <mark>.
  function highlighted(text, figures) {
    const fragment = document.createDocumentFragment();
    let last = 0;
    for (const match of text.matchAll(NUMBER)) {
      if (!figures.has(match[0].replace(/,/g, ""))) continue;
      fragment.append(text.slice(last, match.index));
      fragment.append(el("mark", "", match[0]));
      last = match.index + match[0].length;
    }
    fragment.append(text.slice(last));
    return fragment;
  }

  function renderSources(entry) {
    state.selected = entry;
    const list = $("source-list");
    list.replaceChildren();
    const sources = entry ? entry.sources : [];
    $("evidence-empty").hidden = sources.length > 0;
    $("source-count").textContent = sources.length ? String(sources.length) : "";
    // Figures are highlighted for written answers; text copied from a file would light up every number.
    const figures = entry && entry.mode !== "text" ? numbersIn(entry.text.replace(/\[\d+\]/g, " ")) : new Set();
    // Once the answer is complete, the sources it cites come first.
    const cited = entry && entry.finished
      ? new Set((entry.text.match(/\[\d+\]/g) || []).map((mark) => Number(mark.slice(1, -1))))
      : null;
    const ordered = cited
      ? sources.filter((source) => cited.has(source.number)).concat(sources.filter((source) => !cited.has(source.number)))
      : sources;
    let divided = false;
    for (const source of ordered) {
      const uncited = cited !== null && !cited.has(source.number);
      if (uncited && !divided) {
        list.appendChild(el("li", "source-divider", "Retrieved, but not cited in the answer"));
        divided = true;
      }
      const item = el("li", uncited ? "source is-uncited" : "source");
      item.id = "source-" + source.number;
      const head = el("div", "source-head");
      const name = el("a", "source-name", source.source + (source.page ? ", page " + source.page : ""));
      name.href = fileUrl(source.source);
      name.target = "_blank";
      name.rel = "noopener";
      head.append(el("span", "source-number", String(source.number)), name);
      const meta = el("p", "source-meta", source.named ? "The file you asked about" : "Similarity " + source.score.toFixed(2));
      if (source.ocr) {
        const low = source.ocr_confidence < state.minConfidence;
        meta.append(". ", el("span", low ? "is-warn" : "", "Read from image at " + Math.round(source.ocr_confidence) + "% confidence" + (low ? " (low)" : "")));
      }
      const text = el("p", "source-text");
      text.appendChild(highlighted(source.text, figures));
      item.append(head, meta, text);
      if (/\.(png|jpe?g|webp|bmp)$/i.test(source.source)) {
        const image = el("img", "source-image");
        image.src = fileUrl(source.source);
        image.alt = "Original image: " + source.source;
        image.loading = "lazy";
        item.appendChild(image);
      }
      list.appendChild(item);
    }
  }

  function focusSource(entry, number) {
    if (state.selected !== entry) renderSources(entry);
    document.querySelectorAll(".source.is-active, .cite.is-active").forEach((node) => node.classList.remove("is-active"));
    const item = $("source-" + number);
    if (!item) return;
    item.classList.add("is-active");
    entry.node.querySelectorAll('.cite[data-number="' + number + '"]').forEach((node) => node.classList.add("is-active"));
    openPanel("evidence");
    item.scrollIntoView({ block: "nearest" });
  }

  // ------------------------------------------------------------ asking

  function createEntry(question) {
    $("welcome").hidden = true;
    const node = el("article", "entry is-writing");
    const answer = el("div", "entry-answer");
    node.append(el("p", "entry-question", question), answer);
    $("thread").appendChild(node);
    node.scrollIntoView({ block: "end" });
    return { node, answer, text: "", sources: [], finished: false, mode: "search" };
  }

  // The finished answer, with [1]-style citations turned into buttons.
  function renderAnswer(entry) {
    entry.answer.replaceChildren();
    for (const part of entry.text.split(/(\[\d+\])/)) {
      const match = /^\[(\d+)\]$/.exec(part);
      if (match && Number(match[1]) <= entry.sources.length) {
        const cite = el("button", "cite", match[1]);
        cite.type = "button";
        cite.dataset.number = match[1];
        cite.setAttribute("aria-label", "Show source " + match[1]);
        cite.addEventListener("click", () => focusSource(entry, match[1]));
        entry.answer.appendChild(cite);
      } else if (part) {
        entry.answer.append(part);
      }
    }
  }

  function finishEntry(entry, result) {
    entry.finished = true;
    entry.text = result.answer;
    entry.sources = result.sources;
    entry.mode = result.mode;
    entry.node.classList.remove("is-writing");
    entry.node.classList.add(result.grounded ? "is-ok" : "is-review");
    renderAnswer(entry);

    if (result.warnings.length) {
      const warnings = el("ul", "warnings");
      for (const warning of result.warnings) warnings.appendChild(el("li", "", warning));
      entry.node.appendChild(warnings);
    }
    const foot = el("div", "entry-foot");
    const copied = result.mode === "text"; // a file's own text, not written by the model
    if (!copied || result.sources.length) {
      const verdict = el("span", "verdict " + (result.grounded ? "ok" : "review"));
      const label = !result.grounded ? "Check this answer" : copied ? "Shown as read from the file" : "Checked against the sources";
      verdict.append(icon(result.grounded ? "check" : "alert"), label);
      foot.appendChild(verdict);
    }
    if (result.sources.length) {
      const link = el("button", "entry-sources", result.sources.length === 1 ? "1 source" : result.sources.length + " sources");
      link.type = "button";
      link.addEventListener("click", () => { renderSources(entry); openPanel("evidence"); });
      foot.appendChild(link);
    }
    foot.appendChild(el("span", "", result.cached ? "From cache" : (result.latency_ms / 1000).toFixed(1) + " s"));
    entry.node.appendChild(foot);
    renderSources(entry);
    entry.node.scrollIntoView({ block: "nearest" });
  }

  function failEntry(entry, message) {
    entry.finished = true;
    entry.node.classList.remove("is-writing");
    entry.node.classList.add("is-failed");
    entry.answer.textContent = message;
  }

  function handleEvent(entry, name, payload) {
    if (name === "sources") {
      entry.sources = payload;
      renderSources(entry);
    } else if (name === "token") {
      entry.text += payload;
      entry.answer.textContent = entry.text;
      entry.node.scrollIntoView({ block: "nearest" });
    } else if (name === "done") {
      finishEntry(entry, payload);
    } else if (name === "error") {
      failEntry(entry, payload.detail);
    }
  }

  // Reads the server-sent events of one answer as they arrive.
  async function readStream(response, entry) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n\n")) !== -1) {
        const frame = buffer.slice(0, end);
        buffer = buffer.slice(end + 2);
        let name = "message";
        let data = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event: ")) name = line.slice(7);
          else if (line.startsWith("data: ")) data += line.slice(6);
        }
        if (data) handleEvent(entry, name, JSON.parse(data));
      }
    }
    if (!entry.finished) failEntry(entry, "The answer stopped before it was complete. Try again.");
  }

  async function ask(question) {
    const entry = createEntry(question);
    state.busy = true;
    $("ask-button").disabled = true;
    try {
      const response = await api("/query/stream", { method: "POST", json: { question } });
      if (!response.ok) await readJson(response);
      await readStream(response, entry);
    } catch (error) {
      failEntry(entry, error.message);
    } finally {
      state.busy = false;
      $("ask-button").disabled = false;
    }
  }

  const questionBox = $("question");

  function resizeQuestion() {
    questionBox.style.height = "auto";
    questionBox.style.height = Math.min(questionBox.scrollHeight + 2, 180) + "px";
  }

  questionBox.addEventListener("input", resizeQuestion);
  questionBox.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("ask-form").requestSubmit();
    }
  });

  $("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const question = questionBox.value.trim();
    if (!question || state.busy) return;
    questionBox.value = "";
    resizeQuestion();
    ask(question);
  });

  // ------------------------------------------------------------ theme and side panels

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const dark = theme === "dark";
    $("theme-icon").setAttribute("href", dark ? "#i-sun" : "#i-moon");
    $("theme-toggle").setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  }

  function savedTheme() {
    try { return localStorage.getItem("rag-theme"); } catch (error) { return null; }
  }

  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("rag-theme", next); } catch (error) { /* the choice just is not remembered */ }
  });

  function openPanel(id) {
    const panel = $(id);
    if (getComputedStyle(panel).position !== "fixed") return; // wide screens show it already
    panel.classList.add("is-open");
    $("scrim").hidden = false;
  }

  function closePanels() {
    $("evidence").classList.remove("is-open");
    $("library").classList.remove("is-open");
    $("scrim").hidden = true;
  }

  $("toggle-library").addEventListener("click", () => openPanel("library"));
  $("close-library").addEventListener("click", closePanels);
  $("close-evidence").addEventListener("click", closePanels);
  $("scrim").addEventListener("click", closePanels);
  document.addEventListener("keydown", (event) => { if (event.key === "Escape") closePanels(); });

  applyTheme(savedTheme() || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  boot();
})();
