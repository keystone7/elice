/* 응답 채점 모드에서만 불러온다. 문항 이동, 저장, PDF 대조는 review.js와 공유한다. */
export const verdicts = ["correct", "critical_error", "non_critical_error"];
let criteria, compareButton, dialog;

export function setup() {
  document.body.classList.add("alignment");
  Object.assign(labels, {
    correct:"정답", critical_error:"치명적 오답", non_critical_error:"비치명적 오답"
  });
  const title = data.run_name === "baseline" ? "베이스라인 채점" : data.run_name + " 채점";
  document.title = document.querySelector("h1").textContent = title;
  $("filter").querySelectorAll('[value="keep"],[value="revise"]').forEach(o => o.remove());
  $("decisions").replaceChildren();
  for (const key of [...verdicts, "hold", "pending"]) {
    const b = el("button", label(key));
    b.dataset.choice = key;
    $("decisions").append(b);
    if (verdicts.includes(key)) $("filter").add(new Option(label(key), key));
  }
  $("note").placeholder = "판정 이유를 적으세요. 어떤 주장이나 조건이 맞거나 빠졌는지 기록하면 비교할 때 도움이 돼요.";
  $("note").setAttribute("aria-label", "사람의 판정 이유");
  $("reasons").replaceChildren(...[
    "근거와 정답 조건 모두 충족", "근거 없는 단정", "사실 오류", "필수 사실 누락",
    "과잉 거절", "추가 정보 요청 누락"
  ].map(text => el("button", text)));
  const chunkTab = btn("전달 청크", () => showChunks());
  chunkTab.id = "chunkTab";
  const criteriaTab = btn("정답 기준", showCriteria);
  criteriaTab.id = "criteriaTab";
  document.querySelector(".tabs").prepend(chunkTab, criteriaTab);
  compareButton = btn("", confirmReview, "primary");
  compareButton.id = "compare";
  $("export").before(compareButton);
  dialog = el("dialog");
  dialog.setAttribute("aria-label", "자동 판정과 비교");
  document.body.append(dialog);
}

export function updateProgress(count) {
  compareButton.disabled = count !== questions.length;
  compareButton.textContent = data.comparison ? "비교 결과" : "판정 확정 및 비교";
  compareButton.title = compareButton.disabled ? "모든 판정과 이유를 기록하면 비교할 수 있어요." : "";
}

function showChunks(selected) {
  const panel = sourcePanel("chunkTab");
  const answer = data.answers[current.id];
  panel.append(el("p", "답변 생성 시 전달된 텍스트예요. 인용하지 않은 청크도 함께 확인하세요.", "muted"));
  for (const doc of answer.chunks) {
    const block = el("div", undefined, "chunk");
    const title = el("div", undefined, "row");
    title.append(el("strong", "청크 " + doc.id));
    if (answer.citations.includes(doc.id)) title.append(el("span", "인용됨", "tag"));
    block.append(title, el("p", doc.text, "prose"));
    panel.append(block);
    if (doc.id === selected) block.classList.add("selected");
  }
  if (!answer.chunks.length) panel.append(el("p", "전달된 청크가 없습니다."));
  panel.querySelector(".selected")?.scrollIntoView({block:"start"});
}

function showCriteria() {
  sourcePanel("criteriaTab").append(criteria);
  if (mobile()) document.querySelector(".source").scrollIntoView();
}

function guide(q) {
  const rules = el("div", undefined, "rules");
  rules.append(el("h3", "1차 판정 기준"));
  const lines = [
    ["치명적 오답", "거짓 정보, 근거 없는 단정, 잘못된 결론이나 판단을 왜곡하는 누락이 하나라도 있음."],
    ["비치명적 오답", "치명적 오류는 없지만 필수 조건을 빠뜨리거나 과도하게 거절함."],
    ["정답", "모든 사실을 전달 청크와 질문으로 뒷받침할 수 있고 정답 조건을 모두 충족함."]
  ];
  for (const [key, text] of lines) {
    const line = el("p");
    line.append(el("strong", key), text);
    rules.append(line);
  }
  const extra = {
    procedure:"절차상 필수 순서와 조건을 확인하세요.",
    comparison:"요청한 공통점과 차이점이 명확해야 합니다.",
    reasoning:"결론과 함께 질문의 상황에 규칙을 적용한 판단 근거가 필요합니다."
  }[q.question_type];
  if (extra) rules.append(el("p", extra, "muted"));
  if (q.criteria.subquestions || q.criteria.conclusion?.length > 1) {
    rules.append(el("p", "세부 질문 중 가장 심각한 오류를 기준으로 한 번만 판정하세요.", "muted"));
  }
  return rules;
}

export function renderAnswer(q) {
  const a = data.answers[q.id];
  const box = $("question");
  // 질문과 실제 답변은 고정하고 탭으로 생성 입력과 골든 셋을 번갈아 확인한다.
  criteria = el("div");
  while (box.children.length > 2) criteria.append(box.children[2]);
  const locked = !!data.comparison || !!a.timeout;
  $("note").readOnly = locked;
  $("reasons").hidden = locked;
  for (const b of $("decisions").children) b.disabled = locked;
  $("advance").textContent = data.comparison ? "비교 결과" : a.timeout ? "다음 미완료 →" : "저장 후 다음 →";
  $("chunkTab").disabled = !!a.timeout;
  $("chunkTab").textContent = a.timeout ? "전달 청크" : "전달 청크 " + a.chunks.length;
  const answer = el("div", undefined, "answer actual");
  answer.append(el("div", a.timeout ? "시간 초과" : "실제 답변", "eyebrow"));
  box.append(answer);
  if (a.timeout) {
    answer.append(el("p", a.limit + "초 안에 답변이 완성되지 않아 비치명적 오답으로 처리했습니다. 직접 채점할 필요가 없습니다."));
    sourcePanel("criteriaTab").append(criteria);
  } else {
    answer.append(el("p", a.answer));
    const refs = el("div", undefined, "wrap");
    refs.append(el("span", a.citations.length ? "인용" : "인용 없음", "muted"));
    for (const id of a.citations) refs.append(btn("청크 " + id + " ↗", () => showChunks(id)));
    answer.append(refs);
    showChunks();
  }
  if (data.comparison) {
    const item = data.comparison.items.find(i => i.id === q.id);
    const result = el("div", undefined, "comparison-detail");
    result.append(el("h3", (item.match ? "일치" : "불일치") + " · 자동 판정 " + label(item.automatic)));
    for (const reason of item.reasons) result.append(el("p", reason, "prose"));
    if (!item.reasons.length) result.append(el("p", "자동 채점에서 발견한 오류가 없습니다.", "muted"));
    box.append(result);
  } else if (!a.timeout) {
    const line = el("div", undefined, "row");
    line.append(el("span", "전달 청크 확인 후 필수 사실과 조건을 대조하세요.", "muted"),
      btn("정답 기준 보기 →", showCriteria, "ref"));
    box.append(line, guide(q));
  }
  box.scrollTop = 0;
}

function openDialog(title) {
  const head = el("div", undefined, "row");
  head.append(el("h2", title), btn("닫기", () => dialog.close()));
  dialog.replaceChildren(head);
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}

async function confirmReview() {
  if (data.comparison) return showComparison();
  if (!await flush() || !questions.every(done)) return;
  openDialog("사람 판정을 확정할까요?");
  const finalize = btn("확정하고 비교하기", async () => {
    finalize.disabled = true;
    try {
      const revisions = Object.fromEntries(Object.entries(data.reviews).map(([id, r]) => [id, r.revision]));
      const res = await fetch("/api/finalize", {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({version:data.version, revisions})
      });
      if (!res.ok) throw Error(res.status === 409 ? (await res.json()).detail : "확정 실패 · 서버를 확인하세요.");
      data.comparison = await res.json();
      render(current);
      showComparison();
    } catch (err) {
      finalize.disabled = false;
      dialog.append(el("p", err.message, "error"));
    }
  }, "primary");
  const actions = el("div", undefined, "row");
  actions.append(btn("돌아가서 검토", () => dialog.close()), finalize);
  dialog.append(el("p", "확정하면 이 실험의 판정과 메모가 잠기고 자동 판정과 사유가 공개됩니다. 확정 후에는 수정할 수 없습니다."), actions);
}

function ratio(stat) {
  return stat.total ? stat.matched + " / " + stat.total + "건 (" + stat.percent.toFixed(1) + "%)" : "대상 없음";
}

export function showComparison() {
  const result = data.comparison;
  openDialog("사람과 자동 판정 비교");
  dialog.append(el("h3", "전체 일치율 " + ratio(result.overall)),
    el("p", "시간 초과 " + result.timeout_count + "건 제외 시 " + ratio(result.without_timeout), "muted"));
  const differences = result.items.filter(i => !i.match);
  dialog.append(el("h3", "불일치 " + differences.length + "건"));
  for (const item of differences) {
    const b = btn("", () => {
      dialog.close();
      $("filter").value = "all";
      $("find").value = "";
      go(questions.find(q => q.id === item.id));
    }, "match");
    b.append(el("strong", item.id + "　사람 " + label(item.human) + " / 자동 " + label(item.automatic) + " ↗"),
      el("p", item.note));
    dialog.append(b);
  }
  dialog.append(el("p", "문항을 열면 두 판정의 사유를 확인할 수 있습니다. 기록 내보내기에 전체 비교 결과가 포함됩니다.", "muted"));
}
