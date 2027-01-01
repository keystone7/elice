"use strict";
const $ = id => document.getElementById(id);
const labels = {
  fact:"사실 조회", list:"목록 조회", definition:"정의", calculation:"계산", summary:"요약",
  article_lookup:"조항 탐색", procedure:"절차", comparison:"비교", reasoning:"추론",
  easy:"하", medium:"중", hard:"상", very_hard:"최상",
  answer:"답변", clarify:"정보 요청", abstain:"답변 거절", partial_answer:"부분 답변",
  insufficient_information:"정보 부족", false_premise:"잘못된 전제", insufficient_evidence:"근거 부족",
  required_order:"필수 선후 관계", similarities:"공통점", differences:"차이점",
  reasoning_steps:"판단 근거", conclusion:"필수 결론", premise_correction:"전제 정정",
  required_information:"추가 정보 요청 · 다음 조합 중 하나", subquestions:"세부 질문",
  pending:"미검수", keep:"유지", revise:"수정 필요", hold:"보류",
  "national_rd_innovation_act.pdf":"국가연구개발혁신법",
  "rd_cost_standards.pdf":"국가연구개발사업 연구개발비 사용 기준"
};
const label = key => labels[key] || key;
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}
function btn(text, action, cls, active) {
  const b = el("button", text, cls);
  b.onclick = action;
  if (active !== undefined) b.setAttribute("aria-pressed", active);
  return b;
}

let data, questions, current, dirty = false, saving = null, timer, navigating = false;
let alignment;
const decided = status => (alignment ? alignment.verdicts : ["keep", "revise"]).includes(status);
const record = q => data.reviews[q.id] || {status:"pending", note:"", revision:0};
const done = q => decided(record(q).status) && !!record(q).note.trim();
const compact = text => text.replace(/\s/g, "").toLowerCase();
const mobile = () => window.matchMedia("(max-width:720px)").matches;
const lastKey = () => "golden-review-" + data.version;

function renderList(scroll = false) {
  const count = questions.filter(done).length;
  $("count").textContent = count + " / " + questions.length + " 완료";
  $("bar").max = questions.length;
  $("bar").value = count;
  alignment?.updateProgress(count);
  const filter = $("filter").value, term = compact($("find").value);
  const list = $("list");
  list.replaceChildren();
  for (const q of questions) {
    const status = record(q).status;
    if (filter === "open" ? done(q) : filter !== "all" && filter !== status) continue;
    if (!compact(q.id + q.question + q.metadata.intent).includes(term)) continue;
    const b = btn("", () => go(q), "item");
    b.title = q.question;
    b.setAttribute("aria-current", q === current);
    const draft = !done(q) && decided(status);
    const name = record(q).rule === "timeout" ? "시간 초과" : label(status);
    b.append(el("small", draft ? "이유 필요" : name, draft ? "hold" : status),
      el("strong", q.id), el("span", q.question));
    list.append(b);
  }
  if (!list.childElementCount) list.append(el("p", "조건에 맞는 문항이 없어요.", "muted"));
  if (scroll) list.querySelector('[aria-current="true"]')?.scrollIntoView({block:"nearest"});
}

function renderQuestion(q) {
  $("qid").textContent = q.id;
  const tags = [label(q.question_type), "난이도 " + label(q.metadata.difficulty),
    ...q.special_cases.filter(k => k !== q.expected_behavior).map(label)];
  $("meta").replaceChildren(...tags.map(t => el("span", t)), el("span", label(q.expected_behavior), "action"));
  const box = $("question");
  const answer = el("div", undefined, "answer");
  answer.append(el("div", "모범 답안", "eyebrow"), el("p", q.reference_answer));
  const details = el("details");
  details.append(el("summary", "출제 의도"), el("p", q.metadata.intent));
  box.replaceChildren(el("div", "질문", "eyebrow"), el("h2", q.question), answer, details,
    el("h3", "필수 사실 " + q.required_facts.length + "개"));
  for (const fact of q.required_facts) {
    const item = el("div", undefined, "fact");
    const body = el("div"), refs = el("div", undefined, "wrap");
    for (const id of fact.evidence_ids) {
      const e = q.evidence.find(e => e.id === id);
      refs.append(btn(id + (e.required_for_recall === false ? " (검색 보조) " : "  ") + e.article + " ↗", () => {
        showEvidence(e);
        if (mobile()) document.querySelector(".source").scrollIntoView();
      }, "ref"));
    }
    body.append(el("p", fact.content), refs);
    item.append(el("strong", fact.id), body);
    box.append(item);
  }
  if (!q.required_facts.length) box.append(el("p", "두 문서에 답변할 근거가 없는지 직접 검색해 확인하세요.", "muted"));
  for (const [key, value] of Object.entries(q.criteria)) {
    box.append(el("h3", label(key)));
    if (key === "subquestions") {
      value.forEach((part, i) => {
        const item = el("div", undefined, "part");
        item.append(el("span", label(part.expected_behavior), "tag"),
          el("strong", "  " + (part.fact_ids || []).join(" · ")),
          el("p", (i + 1) + ". " + part.question, "prose"));
        if (part.reason) item.append(el("p", part.reason, "muted"));
        box.append(item);
      });
    } else if (Array.isArray(value)) {
      const list = el(key === "reasoning_steps" ? "ol" : "ul");
      value.forEach(v => list.append(el("li", Array.isArray(v) ? v.join(" + ") : v)));
      box.append(list);
    } else box.append(el("p", value, "prose"));
  }
  box.scrollTop = 0;
}

function sourcePanel(tab) {
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-pressed", b.id === tab);
  $("sources").replaceChildren();
  $("sources").scrollTop = 0;
  return $("sources");
}

function pdfLink(source, page) {
  const a = el("a", "PDF " + page + "쪽 ↗");
  a.href = "/pdf/" + encodeURIComponent(source) + "#page=" + page;
  a.target = "_blank";
  a.rel = "noopener";
  return a;
}

function pageText(source, page, spans) {
  const text = data.documents[source][page];
  const p = el("div", undefined, "page");
  let cursor = 0;
  for (const {start, end} of spans) {
    if (end <= cursor) continue;
    p.append(text.slice(cursor, start), el("mark", text.slice(Math.max(cursor, start), end)));
    cursor = end;
  }
  p.append(text.slice(cursor));
  return p;
}

function showEvidence(e = current.evidence[0], index = 0) {
  if (!e) return showSearch();
  const panel = sourcePanel("evidenceTab");
  const tabs = el("div", undefined, "wrap");
  for (const entry of current.evidence) {
    tabs.append(btn(entry.id + (entry.required_for_recall === false ? " (검색 보조) " : "  ") + entry.article, () => showEvidence(entry), "", entry === e));
  }
  const row = el("div", undefined, "row");
  row.append(el("strong", label(e.source)));
  panel.append(tabs, row);
  if (e.alternatives.length > 1) {
    const choices = el("div", undefined, "wrap");
    e.alternatives.forEach((a, i) => choices.append(btn("인정 위치 " + (i + 1),
      () => showEvidence(e, i), "", i === index)));
    panel.append(choices);
  }
  const byPage = new Map();
  for (const span of e.alternatives[index].spans) {
    if (!byPage.has(span.page)) byPage.set(span.page, []);
    byPage.get(span.page).push(span);
  }
  for (const [page, spans] of byPage) {
    const line = el("div", undefined, "row");
    const occurrence = spans.length === 1 && spans[0].occurrence;
    line.append(el("strong", page + "쪽" + (occurrence ? " · " + occurrence + "번째 등장" : "")),
      pdfLink(e.source, page));
    const quote = el("div", undefined, "quote");
    spans.forEach(s => quote.append(el("p", s.text)));
    panel.append(line, quote);
  }
  for (const [page, spans] of byPage) {
    const line = el("div", undefined, "row page-label");
    const p = pageText(e.source, page, spans);
    line.append(el("strong", "페이지 본문 · " + page + "쪽"),
      btn("강조 위치로 ↓", () => p.querySelector("mark").scrollIntoView({block:"center"})));
    panel.append(line, p);
  }
}

function showSearch() {
  const panel = sourcePanel("searchTab");
  if (!current.evidence.length) panel.append(el("p", "등록 근거가 없어요. 두 문서에서 관련 조항을 검색하세요.", "muted"));
  const links = el("div", undefined, "wrap");
  for (const source of Object.keys(data.documents)) {
    const a = pdfLink(source, 1);
    a.textContent = label(source) + " ↗";
    links.append(a);
  }
  const input = el("input"), results = el("div");
  input.type = "search";
  input.id = "search";
  input.placeholder = "두 PDF에서 검색 · 띄어쓰기 무시";
  input.setAttribute("aria-label", "원문 검색");
  input.oninput = () => {
    const needle = compact(input.value);
    results.replaceChildren();
    if (!needle) return;
    const hits = [];
    for (const [source, pages] of Object.entries(data.documents)) {
      for (const [page, text] of Object.entries(pages)) {
        const normalized = compact(text);
        let at = normalized.indexOf(needle);
        if (at < 0) continue;
        const chars = [...text.matchAll(/\S/g)];
        const spans = [];
        while (at !== -1) {
          spans.push({start:chars[at].index, end:chars[at + needle.length - 1].index + 1});
          at = normalized.indexOf(needle, at + needle.length);
        }
        const {start, end} = spans[0];
        const b = btn("", () => {
          const line = el("div", undefined, "row");
          line.append(btn("← 검색 결과", () => { input.oninput(); panel.scrollTop = 0; }), pdfLink(source, page));
          const p = pageText(source, page, spans);
          results.replaceChildren(line, el("strong", label(source)), p);
          p.querySelector("mark").scrollIntoView({block:"center"});
        }, "match");
        b.append(el("strong", label(source) + " · " + page + "쪽 · " + spans.length + "건"),
          text.slice(Math.max(0, start - 36), end + 48));
        hits.push(b);
      }
    }
    results.append(el("p", hits.length + "개 페이지 · 페이지별 첫 일치 위치", "muted"), ...hits);
  };
  panel.append(links, input, results);
  input.focus({preventScroll:true});
}

function status(message, error = false) {
  $("saving").textContent = message;
  $("saving").className = error ? "error" : "";
  $("retry").hidden = !error;
}

function savedStatus() {
  const r = record(current);
  if (data.comparison) return status("최종 확정 · 읽기 전용");
  if (r.rule === "timeout") return status("시간 초과 · 규칙으로 판정");
  if (!r.revision) return status("자동 저장");
  const needsNote = decided(r.status) && !r.note.trim();
  status(needsNote ? "임시 저장됨 · 이유를 입력하세요" : "저장됨 ✓");
}

function renderChoice() {
  for (const b of $("decisions").children) {
    b.setAttribute("aria-pressed", b.dataset.choice === record(current).status);
  }
}

function change(fields, delay = 0) {
  if (data.comparison || record(current).rule) return;
  data.reviews[current.id] = {...record(current), ...fields};
  renderChoice();
  renderList();
  dirty = true;
  status("저장 중…");
  clearTimeout(timer);
  timer = setTimeout(flush, delay);
}

async function saveChanges() {
  while (dirty) {
    const id = current.id, r = record(current);
    dirty = false;
    try {
      const res = await fetch("/api/review/" + encodeURIComponent(id), {
        method:"PUT", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({version:data.version, revision:r.revision, status:r.status, note:r.note})
      });
      if (res.status === 409) throw Error((await res.json()).detail);
      if (!res.ok) throw Error("저장 실패 · 서버를 확인하세요.");
      const saved = await res.json();
      data.reviews[id].revision = saved.revision;
    } catch (err) {
      dirty = true;
      status(err.message, true);
      return false;
    }
  }
  savedStatus();
  return true;
}

function flush() {
  clearTimeout(timer);
  if (!saving) saving = saveChanges().finally(() => { saving = null; });
  return saving;
}

function render(q) {
  current = q;
  document.querySelector("main").classList.remove("menu-open");
  $("menu").setAttribute("aria-expanded", "false");
  $("prev").disabled = q === questions[0];
  $("next").disabled = q === questions.at(-1);
  $("note").value = record(q).note;
  $("evidenceTab").textContent = "등록 근거 " + q.evidence.length;
  $("evidenceTab").disabled = !q.evidence.length;
  renderList(true);
  renderQuestion(q);
  renderChoice();
  if (alignment) alignment.renderAnswer(q);
  else showEvidence();
  savedStatus();
  try { localStorage.setItem(lastKey(), q.id); } catch {}
  if (mobile()) window.scrollTo(0, 0);
}

async function go(q) {
  if (!q || navigating) return;
  navigating = true;
  if (await flush()) render(q);
  navigating = false;
}
function move(offset) { go(questions[questions.indexOf(current) + offset]); }
async function advance() {
  if (!await flush()) return;
  if (data.comparison) return alignment.showComparison();
  const pos = questions.indexOf(current);
  const next = [...questions.slice(pos + 1), ...questions.slice(0, pos)].find(q => !done(q));
  if (next) await go(next);
  else status(done(current) ? "모든 문항 검수 완료 ✓" : "마지막 문항이에요. 결정과 이유를 확인하세요.");
}

async function init() {
  const res = await fetch("/api/review");
  if (!res.ok) throw Error("검수 기록과 서버 상태를 확인하세요.");
  data = await res.json();
  questions = data.questions;
  if (data.answers) {
    alignment = await import("/static/alignment.js");
    alignment.setup();
  }
  $("find").oninput = $("filter").onchange = () => renderList();
  $("menu").onclick = () => $("menu").setAttribute("aria-expanded",
    document.querySelector("main").classList.toggle("menu-open"));
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  $("searchTab").onclick = showSearch;
  $("evidenceTab").onclick = () => showEvidence();
  $("advance").onclick = advance;
  $("retry").onclick = flush;
  $("export").onclick = async () => { if (await flush()) location.href = "/api/export"; };
  for (const b of $("decisions").children) b.onclick = () => change({status:b.dataset.choice});
  $("note").oninput = () => change({note:$("note").value}, 350);
  for (const b of $("reasons").children) b.onclick = () => {
    const note = $("note");
    note.value += (note.value.trim() ? " · " : "") + b.textContent;
    change({note:note.value});
    note.focus();
  };
  window.addEventListener("beforeunload", ev => {
    if (dirty || saving) {ev.preventDefault(); ev.returnValue = true;}
  });
  document.addEventListener("keydown", ev => {
    if (document.querySelector("dialog[open]")) return;
    if (ev.altKey && ["ArrowRight","ArrowLeft"].includes(ev.key)) {
      ev.preventDefault(); move(ev.key === "ArrowRight" ? 1 : -1);
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key === "Enter") { ev.preventDefault(); advance(); }
  });
  let previous;
  try { previous = localStorage.getItem(lastKey()); } catch {}
  $("loading").hidden = true;
  document.querySelector("main").hidden = false;
  render(questions.find(q => q.id === previous) || questions.find(q => !done(q)) || questions[0]);
}
init().catch(err => { $("loading").textContent = "불러오기 실패 · " + err.message; });
