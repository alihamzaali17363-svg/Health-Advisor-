"use strict";
const $ = (id) => document.getElementById(id);
let lang = localStorage.getItem("health-lang") === "ur" ? "ur" : "en";
let ui = {}, setup = {}, chatId = null, memory = null, busy = false, turn = 0;
let aiOn = false;                                    // send unclear messages and questions to Claude?

/* ---- light and dark ---- */
const dark = matchMedia("(prefers-color-scheme: dark)");
function setTheme() {
  const saved = localStorage.getItem("health-theme");
  document.documentElement.dataset.theme = saved || (dark.matches ? "dark" : "light");
  $("theme").value = saved || "auto";
}
setTheme();
dark.addEventListener("change", setTheme);

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;   // never HTML
  if (className) node.className = className;
  return node;
}

async function call(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error("request failed"), { status: response.status, detail: data.detail });
  return data;
}
const post = (path, body) => call(path, {
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

function options(select, list) {
  const kept = select.value;
  select.replaceChildren(...list.map(([value, text]) => { const o = el("option", text); o.value = value; return o; }));
  select.value = list.some(([value]) => value === kept) ? kept : list[0][0];
}

/* ---- language ---- */
async function setLanguage(next) {
  setup = await call("/api/language/" + next);
  lang = next;
  ui = setup.ui;
  localStorage.setItem("health-lang", lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ur" ? "rtl" : "ltr";
  document.title = ui.title;
  document.querySelectorAll("[data-ui]").forEach((n) => { n.textContent = ui[n.dataset.ui]; });
  $("message").placeholder = ui.placeholder;
  $("message").setAttribute("aria-label", ui.placeholder);
  $("query").setAttribute("aria-label", ui.nav_questions);
  $("complaint").placeholder = ui.complaint_example;
  document.querySelectorAll(".mic").forEach((b) => { b.title = ui.mic; b.setAttribute("aria-label", ui.mic); });
  options($("p-sex"), [["", ui.choose], ["1", ui.male], ["0", ui.female]]);
  options($("p-since"), [["", ui.choose], ...Object.entries(setup.since)]);
  options($("theme"), [["auto", ui.theme_auto], ["light", ui.theme_light], ["dark", ui.theme_dark]]);
  setTheme();
  $("common").replaceChildren(...ui.questions.map((q) => {
    const item = el("li"), b = el("button", q);
    b.type = "button";
    b.addEventListener("click", () => question(q));
    item.append(b);
    return item;
  }));
  $("ai-steps").replaceChildren(...ui.ai_steps.map((step) => el("li", step)));
  $("start-error").textContent = "";
  showAi();
  $("ai-setting").hidden = setup.hosted;
  $("hosted-note").hidden = !setup.hosted;
  $("language").textContent = lang === "ur" ? "English" : "اردو";
  $("language").lang = lang === "ur" ? "en" : "ur";
  buildHeartForm();
  newChat();
}

/* ---- chat ---- */
function bubble(className) {
  const row = el("div", undefined, className === "mine" ? "row own" : "row");
  const box = el("div", undefined, "bubble " + (className || ""));
  row.append(box);
  $("log").append(row);
  return box;
}
function toEnd() {
  const log = $("log"), last = log.lastElementChild;
  if (last && last.offsetHeight > log.clientHeight) last.scrollIntoView({ block: "start" });
  else log.scrollTop = log.scrollHeight;
}

/* Text from Claude: paragraphs, lists and bold, built as page elements and never as HTML. */
function rich(box, text) {
  box.replaceChildren();
  box.classList.add("rich");
  const inline = (node, line) => line.split(/\*\*(.+?)\*\*/).forEach((part, i) => { if (part) node.append(i % 2 ? el("strong", part) : part); });
  let list = null, para = null;
  text.split("\n").forEach((raw) => {
    const line = raw.trim(), item = line.match(/^(?:[-*•]|(\d+)[.)])\s+(.*)/);
    if (item) {
      const tag = item[1] ? "OL" : "UL";
      if (!list || list.tagName !== tag) { list = el(tag); box.append(list); }
      const li = el("li");
      inline(li, item[2]);
      list.append(li);
      para = null;
    } else if (!line) { list = para = null; } else {
      list = null;
      if (para) para.append("\n"); else { para = el("p"); box.append(para); }
      inline(para, line.replace(/^#+\s*/, ""));
    }
  });
}

function newChat() {
  if (chatId) fetch("/api/chat/" + chatId, { method: "DELETE" });
  chatId = memory = null;
  turn += 1;            // a reply still on its way belongs to the old chat
  stopSpeaking();
  $("log").replaceChildren();
  $("start").reset();
  $("start").hidden = false;
  $("talk").hidden = true;
  $("case").hidden = true;
}
function question(text) { openView("check"); send(text); }

/* The case record beside the conversation, updated after every reply. */
const wide = matchMedia("(min-width: 1100px)");
function showCase(reply) {
  const box = $("case-body"), rows = reply.case;
  $("case").hidden = !rows;
  if (!rows) return;
  const facts = el("dl");
  rows.forEach(([k, v]) => facts.append(el("dt", k), el("dd", v)));
  box.replaceChildren(facts);
  const report = [...document.querySelectorAll(".report")].at(-1), best = reply.kind === "result" && (reply.results.concat(reply.also)[0]);
  if (reply.kind === "result") {
    const end = el("dl", undefined, "outcome");
    if (best) end.append(el("dt", ui.outcome), el("dd", best.name), el("dt", ui.which_doctor), el("dd", best.care.doctor));
    const print = el("button", ui.print);
    print.type = "button";
    print.addEventListener("click", () => printCase(report));
    box.append(end, print);
  }
}
function fitCase() { $("case").open = wide.matches; }
wide.addEventListener("change", fitCase);
fitCase();

/* Sends the message; calls onText with the text so far, or with "" when it is withdrawn. Returns the final reply. */
async function ask(message, patient, onText) {
  const response = await fetch("/api/chat/stream", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message, lang, chat: chatId, ai: aiOn, patient, memory }) });
  if (!response.ok) throw new Error("request failed");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let waiting = "", text = "", reply = null;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    const lines = (waiting + value).split("\n");
    waiting = lines.pop();
    lines.filter(Boolean).map((l) => JSON.parse(l)).forEach((part) => {
      if (part.reply) reply = part.reply;
      else { text = part.restart ? "" : text + part.text; onText(text); }
    });
  }
  if (!reply) throw new Error("no reply");
  return reply;
}

async function send(text, shown, patient) {
  text = text.trim();
  if (!text || busy) return;
  busy = true;
  const mine = turn;
  stopSpeaking();
  $("send").disabled = true;
  $("start").hidden = true;
  $("talk").hidden = false;
  document.querySelectorAll("#log .choices button, #log .explain").forEach((b) => { b.disabled = true; });
  const own = bubble("mine");
  own.dir = "auto";
  own.append(el("p", shown || text));
  if (patient && patient.words) own.append(el("small", patient.words));
  const draft = bubble("draft"), dots = el("div", ui.thinking, "waiting");
  draft.append(dots);
  draft.setAttribute("aria-busy", "true");
  toEnd();
  let latest = null;
  const draw = () => {
    if (latest === null || !draft.isConnected) return;
    const log = $("log"), near = log.scrollHeight - log.scrollTop - log.clientHeight < 80;
    if (latest) { rich(draft, latest); draft.classList.add("writing"); } else { draft.classList.remove("writing"); draft.replaceChildren(dots); }
    latest = null;
    if (near) log.scrollTop = log.scrollHeight;
  };
  try {
    const reply = await ask(text, patient, (sofar) => {
      if (mine !== turn) return;
      if (latest === null) requestAnimationFrame(draw);
      latest = sofar;
    });
    if (mine === turn) {
      latest = null;
      const streamed = draft.classList.contains("writing");
      draft.parentElement.remove();
      chatId = reply.chat;
      memory = reply.memory || null;        // the public website keeps the chat here, not on its server
      show(reply, streamed);
    }
  } catch {
    if (mine === turn) { draft.parentElement.remove(); bubble().append(el("p", ui.error)); }
  } finally {
    busy = false;
    $("send").disabled = false;
    if (mine === turn) toEnd();
    $("message").focus();
  }
}

/* ---- Claude on or off ---- */
let aiProblem = "";
function showAi(waiting) {
  $("ai").setAttribute("aria-pressed", String(aiOn));
  $("ai").classList.toggle("wait", Boolean(waiting));
  $("ai").textContent = aiOn ? ui.ai_turn_off : ui.ai_yes;
  $("ai-state").textContent = waiting ? ui.ai_checking : aiOn ? ui.ai_on : aiProblem ? ui["ai_" + aiProblem] || ui.ai_error : ui.ai_off;
  $("ai-steps").hidden = aiProblem !== "signin";
}
function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  setTimeout(() => { $("notice").hidden = true; }, 6000);
}
async function connect() {
  showAi(true);
  aiProblem = "error";
  try { aiProblem = (await post("/api/assistant", {})).problem || ""; } catch { /* shown in the settings */ }
  aiOn = !aiProblem;
  showAi();
}
$("ai").addEventListener("click", () => {
  if ($("ai").classList.contains("wait")) return;
  if (aiOn) { aiOn = false; localStorage.removeItem("health-ai"); showAi(); return; }
  $("consent-text").textContent = ui.ai_notice;
  $("consent").showModal();
});
$("consent-no").addEventListener("click", () => $("consent").close());
$("consent-yes").addEventListener("click", () => {
  $("consent").close();
  localStorage.setItem("health-ai", "yes");
  connect();
});

function askLink(question) {
  const b = el("button", setup.more, "link");
  b.type = "button";
  b.addEventListener("click", () => send(question));
  return b;
}

function meter(level) {
  const line = el("div", undefined, "detail match"), bars = el("span", undefined, "meter");
  bars.setAttribute("aria-hidden", "true");
  for (let i = 0; i < 3; i += 1) bars.append(el("i", undefined, i < { weak: 1, some: 2, strong: 3 }[level] ? "on" : ""));
  line.append(ui.match + ": " + ui[level], bars);
  return line;
}

/* The plan for one condition: what to do, usual treatment, which doctor, how soon. */
function carePlan(care, open) {
  const box = el("details", undefined, "care"), list = el("ul");
  const line = (title, content) => { const row = el("div", undefined, "line"); row.append(el("h4", title), content); box.append(row); };
  box.open = open;
  box.append(el("summary", ui.plan));
  if (care.rule_out) box.append(el("p", ui.rule_out));
  care.home.forEach((h) => list.append(el("li", h)));
  if (care.home.length) line(ui.home_care, list);
  line(ui.usual_treatment, el("p", care.treat));
  line(ui.which_doctor, el("p", care.doctor));
  line(ui.how_soon, el("p", care.when));
  return box;
}

function printCase(box) {
  const open = [...box.querySelectorAll("details")].map((d) => [d, d.open]);
  open.forEach(([d]) => { d.open = true; });
  box.classList.add("print-me");
  document.body.classList.add("printing");
  window.print();
  document.body.classList.remove("printing");
  box.classList.remove("print-me");
  open.forEach(([d, was]) => { d.open = was; });
}

function choices(list) {
  const row = el("div", undefined, "choices");
  list.forEach((b) => {
    const button = el("button", b.label);
    button.type = "button";
    button.addEventListener("click", () => { button.classList.add("picked"); send(b.value, b.label); });
    row.append(button);
  });
  return row;
}

function show(reply, streamed) {
  const box = bubble(reply.kind === "emergency" ? "emergency" : reply.kind === "result" ? "report" : "");
  if (reply.summary) {
    const facts = el("dl", undefined, "print-only");
    reply.summary.forEach(([k, v]) => facts.append(el("dt", k), el("dd", v)));
    box.append(el("h2", ui.report + " (" + new Date().toLocaleDateString(lang === "ur" ? "ur-PK" : "en-GB") + ")", "print-only"), facts);
  }
  if (streamed) box.parentElement.style.animation = "none";      // it is already on the page
  if (reply.kind === "emergency") box.setAttribute("role", "alert");
  if (reply.mode === "offline") {
    box.append(el("span", ui.offline_tag, "note"));
    if (reply.reason === "signin" || reply.reason === "credit") { aiOn = false; aiProblem = reply.reason; showAi(); box.append(el("p", ui["ai_" + reply.reason])); }
  }
  if (reply.mode === "ai") { const text = el("div"); rich(text, reply.messages[0]); box.append(text); }
  else reply.messages.filter(Boolean).forEach((m, i, all) => box.append(el("p", m, reply.progress && !reply.again && i === all.length - 1 ? "question" : "")));
  if (reply.source) {
    if (reply.passage) {
      const p = el("p", reply.passage);
      p.lang = "en"; p.dir = "ltr";
      box.append(p);
    }
    const line = el("p", (reply.passage ? ui.source : ui.related) + ": ", "detail");
    if (/^https?:\/\//.test(reply.source.url)) {
      const a = el("a", reply.source.name);
      a.href = reply.source.url; a.target = "_blank"; a.rel = "noopener noreferrer";
      line.append(a);
    } else line.append(reply.source.name);
    box.append(line);
  }
  if (reply.results && reply.results.length) {
    const list = el("ol", undefined, "results");
    reply.results.forEach((r, i) => {
      const item = el("li");
      const head = el("div", r.name, "name");
      if (r.urgent) head.append(el("span", ui.urgent_tag, "tag"));
      item.append(head, meter(r.level));
      if (r.because.length) item.append(el("div", ui.because + " " + r.because.join(lang === "ur" ? "، " : ", "), "detail"));
      item.append(carePlan(r.care, i === 0), askLink(r.ask));
      list.append(item);
    });
    box.append(list);
  }
  if (reply.also && reply.also.length) {
    if (reply.also_note) box.append(el("p", reply.also_note));
    const list = el("ul", undefined, "results");
    reply.also.forEach((r) => {
      const item = el("li");
      item.append(el("div", r.name, "name"), carePlan(r.care, !reply.results.length), askLink(r.ask));
      list.append(item);
    });
    box.append(list);
  }
  if (reply.general) box.append(el("div", ui.general, "name"), carePlan(reply.general, true));
  (reply.end || []).forEach((m) => box.append(el("p", m, "soon soon-" + reply.urgency)));
  if (reply.cautions) {
    const list = el("ul");
    reply.cautions.forEach((c) => list.append(el("li", c)));
    const note = el("div", undefined, "caution");
    note.append(el("h4", ui.before_medicine), list);
    box.append(note, el("p", ui.disclaimer, "print-only"));
  }
  if (reply.again) box.append(el("p", reply.again, "question"));
  if (reply.progress) {
    const [a, b] = reply.progress, line = el("div", ui.question_of.replace("{a}", a).replace("{b}", b), "progress");
    const bar = el("div", undefined, "bar"), fill = el("i");
    fill.style.width = (100 * (a - 1)) / b + "%";
    bar.append(fill);
    line.append(bar);
    box.append(line);
    setTimeout(() => { fill.style.width = (100 * a) / b + "%"; }, 60);
  }
  if (reply.buttons) box.append(choices(reply.buttons));
  if (reply.suggestions) box.append(choices(reply.suggestions));
  const tools = el("div", undefined, "tools");
  if (reply.kind === "result") {
    const explain = el("button", ui.explain, "main explain"), print = el("button", ui.print, "print");
    explain.type = print.type = "button";
    if (reply.results.length || reply.also.length) { explain.addEventListener("click", () => send("explain_result", ui.explain)); tools.append(explain); }
    print.addEventListener("click", () => printCase(box));
    tools.append(print);
  }
  addSpeaker(box, tools);
  if (tools.childElementCount) box.append(tools);
  showCase(reply);
}

/* ---- voice ---- */
const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let listening = null;
document.querySelectorAll(".mic").forEach((b) => {
  b.hidden = !Recognition;
  b.addEventListener("click", () => {
    if (listening) { listening.stop(); return; }
    if (!sessionStorage.getItem("health-mic") && !confirm(ui.mic_notice)) return;
    sessionStorage.setItem("health-mic", "yes");
    const r = new Recognition(), box = $(b.dataset.for);
    r.lang = lang === "ur" ? "ur-PK" : "en-US";
    r.interimResults = false;
    // Put the words in the box, so mistakes can be corrected before sending.
    r.onresult = (e) => { box.value = (box.value + " " + e.results[0][0].transcript).trim(); box.focus(); };
    r.onerror = (e) => { if (e.error !== "aborted") notice(ui.mic_error); };
    r.onend = () => { listening = null; b.classList.remove("on"); };
    listening = r;
    b.classList.add("on");
    r.start();
  });
});

function voiceFor(code) {
  const all = window.speechSynthesis ? speechSynthesis.getVoices() : [];
  const fits = all.filter((v) => v.lang.toLowerCase().startsWith(code));
  return fits.find((v) => v.localService) || fits[0];
}
function stopSpeaking() { if (window.speechSynthesis) speechSynthesis.cancel(); }
function addSpeaker(box, tools) {
  const text = [...box.querySelectorAll("p, .name, .detail:not(p), h4, .care li, .caution li, .rich li")]
    .filter((n) => !(lang === "ur" && n.lang === "en") && !n.closest(".print-only") && !n.closest("details:not([open])"))
    .map((n) => n.textContent).join(". ");
  if (!voiceFor(lang)) return;             // no voice installed for this language
  const b = el("button", ui.speak, "speak");
  b.type = "button";
  b.addEventListener("click", () => {
    const talking = speechSynthesis.speaking;
    stopSpeaking();
    if (talking) return;
    if (!voiceFor(lang).localService && !sessionStorage.getItem("health-speak")) {
      if (!confirm(ui.speak_notice)) return;
      sessionStorage.setItem("health-speak", "yes");
    }
    const u = new SpeechSynthesisUtterance(text);
    u.voice = voiceFor(lang);
    u.lang = u.voice.lang;
    speechSynthesis.speak(u);
  });
  tools.append(b);
}
if (window.speechSynthesis) speechSynthesis.getVoices();   // starts loading the list

/* ---- heart form ---- */
const YES_NO = ["fbs", "exang"];
function buildHeartForm() {
  const kept = readHeart();
  $("home-fields").replaceChildren();
  $("clinical-fields").replaceChildren();
  $("heart-result").replaceChildren();
  Object.entries(setup.limits).forEach(([name, [low, high]]) => {
    const label = el("label", ui[name]);
    let input;
    if (name === "sex" || YES_NO.includes(name)) {
      input = el("select");
      const words = name === "sex" ? [ui.female, ui.male] : [ui.no, ui.yes];
      options(input, [["", ui.choose], ["0", words[0]], ["1", words[1]]]);
    } else {
      input = el("input");
      input.type = "number"; input.min = low; input.max = high;
      input.step = name === "oldpeak" ? "0.1" : "1";
      input.placeholder = low + " - " + high;
    }
    input.name = name;
    input.value = kept[name] || "";
    label.append(input);
    $(setup.home.includes(name) ? "home-fields" : "clinical-fields").append(label);
  });
}
function readHeart() { return Object.fromEntries(new FormData($("heart-form"))); }

$("heart-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const out = $("heart-result");
  out.replaceChildren();
  document.querySelectorAll(".fields .bad").forEach((n) => n.classList.remove("bad"));
  try {
    const r = await post("/api/heart", readHeart());
    const name = { low: ui.band_low, medium: ui.band_medium, high: ui.band_high }[r.band];
    const scale = el("div", undefined, "scale"), mark = el("i");
    scale.setAttribute("aria-hidden", "true");
    mark.style.insetInlineStart = r.probability * 100 + "%";
    scale.append(mark);
    out.append(el("p", ui.heart_result), el("p", name + " (" + Math.round(r.probability * 100) + "%)", "big"), scale,
      el("p", ui.heart_note), el("p", ui.heart_doctor));
  } catch (error) {
    const field = error.status === 422 && ui[error.detail] ? $("heart-form").elements[error.detail] : null;
    out.append(el("p", field ? ui.heart_bad.replace("{field}", ui[error.detail]) : ui.error));
    if (field) {
      if (field.closest("details")) field.closest("details").open = true;
      field.classList.add("bad");
      field.focus();
    }
  }
});

/* ---- page ---- */
function openView(name) {
  ["check", "questions", "heart", "settings"].forEach((v) => { $(v).hidden = v !== name; });
  document.querySelectorAll("nav button").forEach((b) => {
    if (b.dataset.view === name) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current");
  });
}
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => openView(b.dataset.view)));
$("language").addEventListener("click", () => setLanguage(lang === "ur" ? "en" : "ur"));
$("new").addEventListener("click", () => { newChat(); $("complaint").focus(); });
$("theme").addEventListener("change", () => {
  if ($("theme").value === "auto") localStorage.removeItem("health-theme"); else localStorage.setItem("health-theme", $("theme").value);
  setTheme();
});
$("start").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) return;
  const text = $("complaint").value.trim(), age = $("p-age"), sex = $("p-sex"), since = $("p-since");
  const wrong = !text ? [$("complaint"), ui.need_complaint] : !age.checkValidity() ? [age, ui.need_age] : null;
  $("start-error").textContent = wrong ? wrong[1] : "";
  if (wrong) { wrong[0].focus(); return; }
  const patient = { age: age.value ? Math.floor(Number(age.value)) : null, sex: sex.value ? Number(sex.value) : null, since: since.value || null };
  const words = [age.value && ui.age_short + " " + patient.age, sex, since].map((x) => (x && x.value !== undefined ? x.value && x.selectedOptions[0].textContent : x));
  patient.words = words.filter(Boolean).join(lang === "ur" ? "، " : ", ");
  send(text, undefined, patient);
});
$("complaint").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) $("start").requestSubmit();
});
$("search").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("query").value.trim();
  if (busy || !text) return;
  $("query").value = "";
  question(text);
});
$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (busy) return;
  const text = $("message").value;
  $("message").value = "";
  send(text);
});
setLanguage(lang).then(() => { if (!setup.hosted && localStorage.getItem("health-ai") === "yes") connect(); });
