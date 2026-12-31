# elice

## 평가 설계

- [RAG 평가 기준과 설계 근거](docs/evaluation.md)
- [골든 셋 데이터 구조와 문항 분포](docs/golden_set.md)
- [LLM-as-a-Judge 채점 설계와 단계별 입출력](docs/llm_judge.md)
- [Part B 재현성 점검과 Part C 비교 기준](docs/evaluation.md#8-재현성-점검과-비교-기준)

## 저장된 평가 결과

API 호출 없이 `baseline_v2`의 [평가 리포트](results/baseline_v2/report.json), [판정 일관성](results/baseline_v2/reliability/consistency/report.json), [근거 제거 실험](results/baseline_v2/reliability/ablation/report.json)을 확인할 수 있다. 의존성을 설치한 뒤 `python -m evaluation.report --run baseline_v2 --dry-run`을 실행하면 저장된 기록으로 점수를 다시 계산해 출력한다.

Git에는 `results/baseline_v2/`와 Part C 최종 비교용 `results/part_c_final/`만 포함한다. 최초 실행 결과와 중간 실험은 로컬에 보존한다.

## 한 명령으로 평가 실행

저장소 루트에서 가상환경을 활성화하고 `pip install -r requirements.txt`로 의존성을 설치한다. 아래 [답변 수집](#골든-셋-답변-수집)과 [충실성 평가](#1단계-검색-근거-충실성-평가)의 환경 변수를 모두 설정한다. `data/raw/`의 PDF와 일치하는 인덱스가 없으면 먼저 `python -m app.ingest`를 실행한다.

[통합 실행기](evaluation/pipeline.py)는 답변 수집, 충실성, 정답 조건, 가독성, 근거 품질과 Recall@5, 리포트 생성을 차례로 실행한다. 서버를 띄울 필요는 없다. 실제 실행에는 임베딩, 답변 생성, 채점 API 비용이 발생할 수 있다.

```powershell
# 파일 변경과 API 호출 없이 첫 문항의 시작 단계 확인
python -m evaluation.pipeline --run baseline --limit 1 --dry-run

# 첫 문항을 채점하고 중간 리포트 생성
python -m evaluation.pipeline --run baseline --limit 1

# 같은 실험에서 남은 작업 실행
python -m evaluation.pipeline --run baseline --resume
```

처음부터 전체 30문항을 실행하려면 새 실험명으로 `python -m evaluation.pipeline --run baseline`을 실행한다. 기존 실험은 `--resume`이 필요하다. `--limit N`은 골든 셋 순서로 미완료 문항을 최대 N개 선택하고, 모든 단계에서 같은 문항을 처리한다. 실행 계획을 보려면 `--resume`에도 `--dry-run`을 붙일 수 있다.

결과는 `results/<실험명>/report.json`에서 확인한다. 분량 제한으로 일부만 실행하면 전체 종합 점수는 보류한다. 실행 오류가 있으면 원인을 해결한 뒤 같은 실험을 재개한다. 사람의 검수가 필요한 문항은 자동으로 재채점하지 않는다. [재개와 종료 규칙](docs/evaluation.md#통합-실행과-재개)을 참고한다.

## 골든 셋 답변 수집

저장소 루트에서 가상환경을 활성화하고 `pip install -r requirements.txt`로 의존성을 설치한다. `.env`에 `API_KEY`, `EMBEDDING_BASE_URL`, `LLM_BASE_URL`, `LLM_MODEL`을 설정한다. `EMBEDDING_MODEL`의 기본값은 `text-embedding-3-small`이다. 인덱스가 없으면 먼저 `python -m app.ingest`를 실행한다. 색인 생성과 답변 수집은 외부 API 비용이 발생할 수 있다.

```powershell
# 새 실험에서 첫 문항만 실행
python -m evaluation.runner --run baseline --limit 1

# 나머지 문항을 이어서 실행
python -m evaluation.runner --run baseline --resume
```

처음부터 30문항을 모두 실행하려면 새 실험명으로 `python -m evaluation.runner --run experiment_01`을 실행한다. 서버를 따로 띄울 필요는 없다. [실행기](evaluation/runner.py)는 `results/<실험명>/`에 실행 설정과 문항별 응답 기록을 저장한다. 이 단계에서는 답변을 수집하며 채점과 점수 집계는 후속 단계다.

## 1단계 검색 근거 충실성 평가

[채점 클라이언트](evaluation/client.py)는 생성 모델의 `LLM_BASE_URL`, `LLM_MODEL`과 별개로 다음 변수를 읽는다. `JUDGE_BASE_URL`은 해당 모델의 OpenAI 호환 기본 주소로 설정한다. 별도 키가 필요할 때만 `JUDGE_API_KEY`를 지정하고, 생략하면 기존 `API_KEY`를 사용한다.

```dotenv
JUDGE_BASE_URL=https://mlapi.run/<Terra 엔드포인트 ID>/v1
JUDGE_MODEL=gpt-6.1-terra
```

먼저 `evaluation.runner`로 답변을 수집한다. [채점 실행기](evaluation/judge.py)는 같은 실험의 `responses.jsonl`에 저장된 문항만 사용한다. `--dry-run`은 API 호출이나 파일 변경 없이 [채점 지침](evaluation/prompts/faithfulness.txt)과 함께 보낼 질문, 청크, 최종 답변을 화면에 표시한다.

```powershell
# 첫 문항의 채점 입력만 확인
python -m evaluation.judge --run baseline --stage faithfulness --limit 1 --dry-run

# 첫 문항 채점 (Terra 호출 비용 발생 가능)
python -m evaluation.judge --run baseline --stage faithfulness --limit 1

# 아직 채점하지 못한 문항부터 이어서 실행
python -m evaluation.judge --run baseline --stage faithfulness --resume
```

`--ids Q05 Q15 Q30`으로 문항을 선택할 수 있다. `--limit`을 함께 쓰면 선택한 문항 중 골든 셋 순서로 최대 N건을 처리한다. 이미 충실성 채점 기록이 있으면 `--resume`을 사용한다. 같은 실험에서 답변 수집과 채점은 순서대로 실행한다.

판정은 `results/<실험명>/evaluations.jsonl`에 문항당 한 줄로 저장한다. 근거 없는 주장이 있으면 치명적 오답, 답변 생성 시간 초과는 비치명적 오답이다. 충실성을 통과하면 2단계에서 정오를 판정한다.

## 2단계 정답 조건 평가

같은 실험의 1단계 결과 중 충실성을 통과한 문항만 대상으로 한다. [채점 지침](evaluation/prompts/correctness.txt)에서 문항별로 필요한 부분을 골라 실제 전달 청크, 골든 셋 원문과 정답 조건을 함께 제공한다. `--dry-run`은 API를 호출하거나 파일을 변경하지 않는다.

```powershell
# 첫 대상 문항의 실제 지침과 채점 입력 확인
python -m evaluation.judge --run baseline --stage correctness --limit 1 --dry-run

# 첫 대상 문항만 채점 (Terra 호출 비용 발생 가능)
python -m evaluation.judge --run baseline --stage correctness --limit 1

# 나머지 대상 문항과 2단계 채점 실패 문항만 실행
python -m evaluation.judge --run baseline --stage correctness --resume
```

첫 실행 때는 `--resume` 없이 1단계 기록에 `correctness`를 추가한다. `--ids`와 `--limit`도 지원한다. 1단계를 실행하지 않은 문항과 통과하지 못한 문항은 자동으로 건너뛴다. 2단계가 완료되면 `verdict`에서 정답, 치명적 오답, 비치명적 오답을 구분할 수 있다. 채점 실패와 검수 대기는 판정을 보류한다.

## 3단계 가독성 평가

2단계에서 정답으로 확정한 문항만 [가독성 지침](evaluation/prompts/readability.txt)으로 평가한다. 정상적인 답변 거절과 추가 정보 요청도 정답이면 포함한다. 앞 단계의 판정과 사유, 모범 답안, 검색 청크는 채점 모델에 보내지 않는다.

```powershell
# 첫 정답 문항의 지침과 입력만 확인 (API 호출 및 파일 변경 없음)
python -m evaluation.judge --run baseline --stage readability --limit 1 --dry-run

# 첫 정답 문항을 채점 (Terra 호출 비용 발생 가능)
python -m evaluation.judge --run baseline --stage readability --limit 1

# 아직 채점하지 않은 정답 문항과 가독성 채점 실패 문항을 이어서 실행
python -m evaluation.judge --run baseline --stage readability --resume
```

`evaluations.jsonl`의 `readability.raw_result`에 원점수와 감점 사유를, `readability.scores`에 환산한 항목별 점수를 기록한다. 복합 질문은 두괄식 최저점을 사용하고 요약형은 간결성만 3배로 계산한다. `normalized_score`는 일반형 8점, 요약형 12점 만점을 100점으로 환산한 값이다.

오답은 `skipped`로 저장한다. 가독성 채점 실패 시 `status`는 `failed`, 점수는 `null`로 남으며 정답 판정은 유지된다.

## 근거 품질과 Recall@5 계산

답변 수집 때 사용한 PDF를 `data/raw/`에 둔다. [지표 계산 모듈](evaluation/metrics.py)은 원문을 다시 전처리한 뒤 저장된 검색 청크와 최종 인용을 [골든 셋의 원문 위치](docs/golden_set.md#원문-위치와-여러-페이지에-걸친-근거)에 대조한다. 임베딩과 LLM API를 호출하지 않는다.

```powershell
# 첫 문항의 계산 결과만 확인
python -m evaluation.judge --run baseline --stage metrics --limit 1 --dry-run

# 정오 판정 후 두 지표를 문항별로 저장
python -m evaluation.judge --run baseline --stage metrics

# 새로 수집했거나 판정이 확정된 문항을 이어서 계산
python -m evaluation.judge --run baseline --stage metrics --resume
```

답변 수집 직후에도 Recall@5를 계산할 수 있다. 이때 정오가 미확정인 문항의 근거 품질은 `pending`으로 두고, 정오 판정 후 위의 `--resume` 명령으로 채운다. 가독성 채점은 두 지표에 영향을 주지 않는다.

| `evaluations.jsonl`의 필드 | 평가 대상과 기록 내용 |
|---|---|
| `metrics.recall_at_5` | 필수 근거가 있는 문항의 상위 5개 청크에서 온전히 찾은 근거 ID와 점수. 검색 전 시간 초과는 0점이며 검색을 마쳤다면 확보한 청크로 계산한다. |
| `metrics.evidence_quality` | 필수 근거가 있는 정답의 최종 인용에서 중복을 제거한 글자 수, 필수 근거와 겹친 글자 수, 온전히 인용한 근거 ID, 정밀도, 인용률과 점수. 인용이 없으면 0점이다. |

각 지표의 `score`는 100점 만점이다. 평가 제외(`skipped`)와 판정 대기(`pending`)는 `null`로 구분한다. [계산식과 예시](docs/evaluation.md#4-근거-품질)를 참고한다.

## 실험 리포트 생성

세 단계 채점과 지표 계산을 마치면 [리포트 모듈](evaluation/report.py)로 결과를 집계한다. 저장된 실행 설정과 응답, 판정, 골든 셋을 사용하며 API 호출은 없다.

```powershell
# 저장 없이 전체 JSON 미리 보기
python -m evaluation.report --run baseline --dry-run

# results/baseline/report.json 생성 또는 갱신
python -m evaluation.report --run baseline
```

`summary`에서 판정별 문항 수, 지표별 평균과 대상 수, 2차 종합 점수를 확인한다. `by_question_type`과 `by_difficulty`는 유형과 난이도별 성적을, `diagnostics`는 원인별 문항 ID와 환각률, 과잉 거절률을 보여준다. `timings_ms`와 `api_usage`에는 단계별 소요 시간과 토큰 사용량이 있다.

미완료 문항이 있으면 중간 리포트를 저장하고 종료 코드 1을 반환한다. `incomplete`에서 문항별로 남은 작업을 확인하고 해당 단계 실행 후 리포트를 다시 생성한다. 이때까지 `summary.secondary_score`와 `ranking_key`는 `null`이다. [집계 규칙](docs/evaluation.md#실험-리포트)을 참고한다.

## 평가 모델 신뢰성 검증

[검증 도구](evaluation/reliability.py)는 최초 1차 채점이 끝난 실험의 질문·생성 입력·답변을 고정한다. 임베딩과 답변 생성을 다시 실행하지 않는다. 아래 미리 보기는 저장된 `baseline_v2`를 사용한다. 실제 검증 실행 예시의 `baseline`은 위에서 새로 평가한 실험이다. 실행 전에 실험명과 근거 제거 계획을 해당 기록에 맞춘다.

### 1. 판정 일관성

```powershell
# 최초 채점과 입력이 같은지 검사하고 추가 채점 건수만 확인
python -m evaluation.reliability consistency --run baseline_v2 --dry-run

# 2회차와 3회차를 순차 실행 (채점 API 비용 발생)
python -m evaluation.reliability consistency --run baseline
```

기존 1회차에 이어 충실성과 정답 조건을 두 번 더 채점한다. 충실성 실패는 치명적 오답으로 확정하고 해당 회차의 정답 조건은 생략한다. 시간 초과 문항은 세 회차 모두 비치명적 오답으로 처리한다. `baseline_v2`에서는 시간 초과 2건을 제외한 28문항을 두 번씩 처리한다. 재시도를 제외하면 최대 112회 호출한다.

세 번의 최종 판정이 모두 같은 문항의 비율을 전체와 시간 초과 제외로 나눠 보고한다. 이 실험은 평가 모델별로 한 번만 수행한다.

### 2. 충실성 프롬프트 검증

```powershell
# 질문, 답변과 실제 전달 청크를 출력한다. [[ ]]로 표시된 원문이 제거 대상이다.
python -m evaluation.reliability ablation --run baseline_v2 --preview

# 새 실험의 실제 답변에 맞춰 계획을 조정한 뒤 제거 범위 확인
python -m evaluation.reliability ablation --run baseline --preview

# 새 실험의 5문항을 검토한 뒤 충실성만 다시 채점 (채점 API 비용 발생)
python -m evaluation.reliability ablation --run baseline
```

[기본 계획](data/evaluation/ablation_plan.json)은 Q01, Q02, Q09, Q10, Q20을 후보로 제시한다. 작성자가 최초 판정과 무관하게 원래 청크가 답변의 모든 사실을 뒷받침하는지, 표시된 부분을 빼면 핵심 주장의 근거가 다른 곳에도 남지 않는지 확인한다. 다른 계획은 `--plan 경로.json`으로 지정할 수 있다.

계획은 서로 다른 5문항을 담은 JSON 배열이다. 각 항목의 `id`는 문항 번호, `fact_id`는 골든 셋의 필수 사실 번호, `claim`은 실제 답변에서 그대로 발췌한 핵심 주장이다. 도구가 해당 사실에 연결된 모든 근거의 대체 위치와 겹친 청크를 원문 좌표로 찾아 해당 범위만 제거한다. 추가로 지울 단서가 있으면 `extra_text`에 실제 원문 문자열을 배열로 넣는다. 등록 근거 하나가 여러 사실을 지지하면 다른 주장에도 영향을 줄 수 있으므로 결과의 `unsupported_claims`를 함께 검토한다.

최초 충실성 통과 후 근거 제거 시 실패한 경우만 성공으로 센다. 제거한 입력에는 골든 셋이나 실험 계획을 추가하지 않는다. 충실성 프롬프트를 바꿀 때만 같은 방식으로 재검증한다. 변경한 지침으로 채점한 기준 실행이 필요하다.

### 재개와 결과 확인

두 실험 모두 `--dry-run`으로 비용과 저장 없이 계획을 확인하고, `--limit 1`로 한 회차의 한 문항만 먼저 실행할 수 있다. 실제 호출 전 최초 평가와 모델, 주소, 프롬프트 및 채점 설정을 대조한다. 각 채점 단계가 끝날 때마다 저장하며, 중단되면 같은 명령에 `--resume`을 추가한다. 완료된 단계는 재사용하고 실패한 단계만 다시 시도한다. 검수 대기 상태는 자동 재시도하지 않는다.

```powershell
python -m evaluation.reliability consistency --run baseline --resume
python -m evaluation.reliability ablation --run baseline --resume
```

결과는 `results/<실험명>/reliability/consistency/`와 `results/<실험명>/reliability/ablation/`에 각각 저장한다. `experiment.json`에는 기준 기록의 해시와 설정, `*.jsonl`에는 추가 채점의 입력과 응답, `report.json`에는 성공률과 문항별 판정·사유, 미완료 목록, 추가 사용량이 담긴다. 미완료 문항이 있으면 전체 비율은 `null`이다. 원래 성적과 사람의 검수 기록은 변경하지 않는다.

## 테스트

외부 API를 호출하지 않고 실행기와 채점 클라이언트, 데이터 검증 테스트를 실행할 수 있다.

```powershell
python -m unittest discover -s tests -v
```
