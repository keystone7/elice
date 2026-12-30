# elice

## 평가 설계

- [RAG 평가 기준과 설계 근거](docs/evaluation.md)
- [골든 셋 데이터 구조와 문항 분포](docs/golden_set.md)
- [LLM-as-a-Judge 채점 설계와 단계별 입출력](docs/llm_judge.md)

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

`--ids Q05 Q15 Q30`으로 문항을 선택할 수 있다. `--limit`을 함께 쓰면 선택한 문항 중 골든 셋 순서로 최대 N건을 처리한다. 이미 `evaluations.jsonl`이 있으면 `--resume`을 사용한다. 같은 실험에서 답변 수집과 채점은 순서대로 실행한다.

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

오답은 `skipped`로 저장한다. 가독성 채점 실패 시 `status`는 `failed`, 점수는 `null`로 남으며 정답 판정은 유지된다. 현재 각 단계를 독립 실행할 수 있다. 근거 품질, Recall@5 계산과 리포트 집계는 후속 구현 범위다.

## 테스트

외부 API를 호출하지 않고 실행기와 채점 클라이언트, 데이터 검증 테스트를 실행할 수 있다.

```powershell
python -m unittest discover -s tests -v
```
