# 국가연구개발 법령 질의응답과 RAG 평가

[프로젝트 개요와 빠른 실행](../README.md) · [상세 보고서](full_report.md)

국가연구개발혁신법과 국가연구개발사업 연구개발비 사용 기준에서 질문의 근거를 찾아 답변과 인용 위치를 반환한다. 법령을 잘못 안내할 위험을 줄이는 것을 우선하고, 그다음으로 답할 수 있는 질문에 얼마나 빠짐없이 답했는지 평가했다.

**30문항을 각각 3회 평가한 결과, 고정 길이 벡터 검색에서 계층형 청킹·하이브리드 검색·참조 연결로 바꾸자 문항별 정답이 12건에서 21건으로 늘고 치명적 오답은 3건에서 0건으로 줄었다.** 다만 서비스처럼 답변을 한 번씩 셌을 때는 최종 구성의 90회 중 57회가 정답이고 4회는 치명적 오답이었다. 두 집계의 차이를 [개선 실험 보고서](#개선-실험-보고서)에서 분석한다.

[빠른 시작](#빠른-시작) · [최종 아키텍처](#최종-아키텍처) · [평가 설계](#평가-설계) · [다섯 방식 비교 결과](#결과) · [재실험 방법](#part-c-다섯-방식-재실험)

## 빠른 시작

**평가자가 서버를 처음 실행하기 전에 인덱스를 별도 명령으로 생성해야 한다.** Docker에서는 `docker compose run --rm ingest`, 로컬 가상환경에서는 `python -m app.ingest`를 사용한다. 이미지 빌드나 서버 시작만으로는 문서 임베딩을 요청하지 않는다. 인덱스가 없으면 서버가 생성 명령을 안내하고 종료한다.

### Docker Compose로 실행

저장소 루트에서 Docker와 Compose를 사용한다. Windows에서는 Docker Desktop의 Linux 컨테이너 환경을 사용한다. Python 가상환경으로 직접 실행할 경우 [로컬 실행 절차](#로컬-가상환경으로-실행)를 따른다.

1. [`.env.example`](../.env.example)을 복사해 `.env`를 만든다. 기존 파일이 있으면 그대로 사용한다. 엘리스 공용 `API_KEY`와 모델별 `EMBEDDING_BASE_URL`, `LLM_BASE_URL`을 입력한다. 자동 평가에는 [채점 모델 설정](#1단계-검색-근거-충실성-평가)도 필요하다. 키는 컨테이너 실행 시 주입한다.
2. 공통 이미지를 빌드하고 청킹을 점검한다. 아래 두 명령은 엘리스 API를 호출하지 않는다.

```sh
docker compose build api
docker compose run --rm ingest --dry-run
```

3. **인덱스를 생성한다.** 이 단계에서 문서 임베딩 비용이 발생한다. 현재 PDF 두 개의 기본 청크 수는 595개다. 저장 완료 메시지를 확인한 뒤 다음 단계로 진행한다.

```sh
docker compose run --rm ingest
```

4. 서버를 시작한다. [상태 확인](http://127.0.0.1:8000/health)에서 `{"status":"ok"}`가 반환되면 [API 문서](http://127.0.0.1:8000/docs)에서 `POST /ask`를 호출할 수 있다.

```sh
docker compose up api
```

5. 별도 터미널에서 평가한다. 평가는 서버와 독립적으로 같은 인덱스를 읽는다. 실행 계획 확인은 무료이며 실제 질의응답과 평가에는 API 비용이 발생한다.

```sh
# 실행 계획만 확인
docker compose run --rm evaluate --run final_hybrid --repeat 3 --dry-run

# 실제 평가 및 집계 (30문항 × 3회)
docker compose run --rm evaluate

# 도중에 중단된 경우에만 사용
docker compose run --rm evaluate --run final_hybrid --repeat 3 --resume
```

집계 파일은 호스트의 `results/final_hybrid/aggregate.json`에 저장된다. 새 평가를 시작할 때는 `docker compose run --rm evaluate --run second_hybrid --repeat 3`처럼 새 이름을 사용한다. 모의 API 기반 테스트는 인덱스 생성 전에도 `docker compose run --rm test`로 실행할 수 있다.

**Docker 검증 범위** — Windows 11의 Docker Desktop과 WSL 2에서 이미지를 빌드하고 테스트 146개를 통과했다. PDF 68쪽에서 벡터 595개(1,536차원)를 생성하고 다시 읽어 검증했다. 이어서 `/health`, `/docs`, `POST /ask`와 실제 답변을 확인했다. 아래 명령으로 Q01의 생성·교차 채점·지표 계산과 호스트의 결과 파일 4개 저장까지 확인했다. 이 명령은 유료이며, 1문항만 실행하므로 29문항 미완료와 종합 점수 보류가 정상이다. 전체 비교 실험은 로컬 Python 환경에서 수행했다.

```sh
docker compose run --rm evaluate --run docker_smoke --limit 1
```

**인덱스 재사용과 갱신**

- [Compose 설정](../compose.yaml)에서 `ingest`만 공유 볼륨 `index`에 쓸 수 있다. 서버와 평가기는 읽기 전용으로 사용한다. 로컬 가상환경에서 만든 `data/index/`와 Docker 볼륨은 별개다.
- `docker compose down` 후에도 인덱스가 유지된다. 같은 문서와 설정으로 다시 시작할 때는 `docker compose up api`만 실행한다. `docker compose down -v`는 인덱스 볼륨까지 삭제하므로 다음 실행 전에 다시 생성해야 한다.
- PDF나 청킹 코드를 변경하면 서버를 중지하고 이미지를 다시 빌드한 뒤 인덱스를 새로 생성한다. 임베딩 모델을 변경한 경우에도 다시 생성한다. 생성이 끝나면 서버를 다시 시작한다.

### 로컬 가상환경으로 실행

저장소 루트에서 실행한다. 개발 환경은 Windows PowerShell과 Python 3.14.6이다. 서버에 필요한 API 키와 모델별 주소를 준비한다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

[환경 변수 예시](../.env.example)를 참고해 `.env`의 `API_KEY`, `EMBEDDING_BASE_URL`, `LLM_BASE_URL`을 채운다. 주소에는 모델별 엔드포인트와 `/v1`까지 포함한다. 자동 채점까지 실행할 때만 [채점 모델 설정](#1단계-검색-근거-충실성-평가)을 추가한다. 실제 키가 담긴 `.env`는 Git에서 제외한다.

```powershell
# 원문과 청킹만 점검한다. API를 호출하지 않는다.
python -m app.ingest --dry-run

# 인덱스가 없거나 원문·청킹 방식·임베딩 모델이 바뀌었을 때 한 번 실행한다.
python -m app.ingest

# 기본 서버를 실행한다.
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

[상태 확인](http://127.0.0.1:8000/health)으로 서버와 인덱스가 준비됐는지 확인한다. [API 문서](http://127.0.0.1:8000/docs)의 `POST /ask`에는 다음 형식으로 질문을 보낸다. 질문은 공백 포함 최대 1,000자다.

```json
{"question": "직접비와 간접비는 어떻게 다른가요?"}
```

평가는 서버와 독립적으로 실행한다. 별도 터미널에서 같은 가상환경을 활성화하거나 서버를 종료한 뒤 실행한다. 색인 생성, 질의응답, 실제 평가에는 API 비용이 발생한다.

```powershell
# 30문항을 3회 평가할 계획만 확인한다.
python -m evaluation.pipeline --run final_hybrid --repeat 3 --dry-run

# 실제 평가와 집계. 중단 후에는 같은 명령에 --resume을 붙인다.
python -m evaluation.pipeline --run final_hybrid --repeat 3
```

집계는 `results/final_hybrid/aggregate.json`에서 확인한다. 전체 다섯 방식을 비교하려면 [별도 비교 명령](#part-c-다섯-방식-재실험)을 사용한다.

## 최종 아키텍처

```mermaid
flowchart TD
    PDF[PDF 두 문서] --> Parse[페이지별 추출 및 정제]
    Parse --> Split[법령 구조에 따른 청킹 및 중복 제거]
    Split --> Index[청크 메타데이터와 임베딩 저장]
    API[FastAPI POST /ask] --> Ask["ask()"]
    Eval[평가 실행기] -->|질문만 전달| Ask
    Ask --> Search[벡터 검색과 BM25 검색]
    Index --> Search
    Search --> RRF[RRF 상위 5개]
    RRF --> Link[직접 참조 청크 최대 3개 추가]
    Link --> Luna[Luna 답변 생성]
    Luna --> Response[답변과 출처]
    Response -. 평가 시 실행 기록 .-> Judge[충실성과 정답 조건 채점]
    Judge --> Report[검색 및 인용 지표 계산과 3회 집계]
```

### 데이터와 기술 선택

- **두 문서의 관계** — Q21에 답하려면 [혁신법](../data/raw/national_rd_innovation_act.pdf)의 직접비·간접비 구분 기준과 [연구개발비 사용 기준](../data/raw/rd_cost_standards.pdf)의 개별 항목 분류를 함께 찾아야 한다. 이런 복수 문서 검색을 평가할 수 있고 조문 번호와 페이지로 근거를 대조할 수 있어 두 문서를 선택했다. 답변 범위는 저장소의 PDF 판본으로 한정한다.
- **Python, pypdf, FastAPI, Pydantic** — PDF에서 추출한 텍스트의 페이지와 문자 범위를 보존해 검색 결과와 정답 근거를 대조한다. API는 [요청·응답 스키마](../app/schemas.py)를 검증하고 같은 정의로 테스트 화면을 제공한다. 이미지로만 된 PDF나 복잡한 표는 별도의 추출 검증이 필요하다.
- **NumPy와 BM25** — 595개 벡터는 전부 비교할 수 있어 별도 DB 운영 부담과 근사 검색 오차를 피했다. 원문에서 키워드 색인도 구성하므로 두 검색기가 같은 청크 ID를 공유한다. 문서가 늘면 전체 벡터를 비교하는 시간과 프로세스별 메모리 사용량도 증가한다.
- **엘리스 ML API** — 여러 차례 색인을 만들고 답변을 반복 평가하는 비용을 고려해 임베딩에 `text-embedding-3-small`, 생성에 `gpt-6-luna`를 사용했다. 검색 방식의 영향을 비교하도록 다섯 구성에서 같은 생성 모델과 [프롬프트](../app/prompts/generation.txt)를 유지했다. 더 큰 모델과의 성능 차이는 측정하지 않았다.

### 서비스와 평가의 차이

- **공통 처리**는 [app.rag.ask](../app/rag.py)가 담당한다. [기본 설정](../app/config.py)에 따라 두 검색기가 같은 청크를 사용하며 BM25 색인은 시작할 때 본문으로 구성한다. RRF로 순위를 결합한 뒤 최초 5개가 직접 참조한 청크만 추가한다.
- **서비스**는 인덱스를 시작 시 한 번 읽고 질문마다 답변을 한 번 생성한다. 검색 결과가 없으면 모델 호출 없이 거절한다. 근거가 일부만 있거나 사용자 정보가 부족한 경우에는 생성 모델이 답변 범위와 추가 질문을 결정한다. 서비스 자체의 10초 제한은 없으며 외부 요청에는 SDK 기본 타임아웃과 일시적 오류에 대한 최대 2회 재시도가 적용된다.
- **평가**는 [별도 프로세스](../evaluation/worker.py)에서 같은 함수를 직접 호출한다. 검색부터 생성까지 문항당 10초를 적용하고, 검색 문맥·모델 입력·응답·단계별 소요 시간을 기록한다. 세 번의 독립 실행에서 문항별 판정을 집계한다. 서비스는 평가 모듈이나 골든 셋을 읽지 않는다. [Oracle 실험](oracle_context.md)만 검색을 생략하고 등록 근거를 생성기에 전달한다.

서버의 기본 설정은 `RAG_INDEX_DIR=data/index/deduplicated_ws`, `RAG_RETRIEVER=hybrid`, `LINK_REFERENCES=1`이다. 서버 실행 전에 환경 변수로 재정의할 수 있다. CLI는 아래 옵션으로 실험을 구분한다. `--index-dir`을 직접 지정한 경우에는 색인 생성과 검색에 같은 경로를 사용한다.

| 구성 | 검색·평가 CLI 옵션 |
|---|---|
| 기본 하이브리드 + 참조 | 생략 가능 |
| BM25 + 참조 | `--retriever bm25` |
| 벡터 + 참조 | `--retriever vector` |
| 계층형 벡터 | `--retriever vector --no-link-references` |
| 고정 길이 벡터 | `--index-dir data/index --retriever vector --no-link-references` |

## 평가 설계

### 골든 셋 구축과 한계

1. 질문 의도별로 정답의 필수 조건을 먼저 정했다. 사실 조회는 값과 적용 조건을, 절차는 선후 관계를, 비교는 요청한 차이를, 추론은 결론에 이르는 근거까지 요구한다. 전제 오류, 정보 부족, 일부만 답할 수 있는 상황도 배정했다.
2. 배정표와 PDF를 바탕으로 생성형 AI로 질문 초안을 만든 뒤 모범 답안과 필수 사실을 작성했다. 각 사실에 근거 ID를 연결하고, PDF에서 추출한 원문의 페이지와 문자 범위를 등록했다. [자동 테스트](../tests/test_golden_set.py)로 원문 위치와 참조 관계를 확인했다.
3. 작성자가 30문항의 질문·답안·근거를 대조하고 Q06의 형식 조건과 Q24의 추가 정보 요청 기준을 수정해 [v2](../data/evaluation/golden_set_v2.json)를 확정했다. 이후 [근거 완전성 검토](golden_set_audit.md)에서 Q03의 통지 기산점처럼 근거가 빠진 사례를 발견했다. 10문항을 수정한 [v3](../data/evaluation/golden_set.json)로 다섯 방식을 다시 실행했다. v2의 사람 검수 기록은 v3 수정본에 승계하지 않았다.

30문항의 기대 행동은 전체 답변 24건, 부분 답변 3건, 근거 부족 거절 2건, 추가 정보 요청 1건이다. 여러 조항을 종합하는 능력을 보려고 추론 6건, 비교 4건, 요약 4건을 의도적으로 배정했다. 검수 과정에서 질문이 지나치게 정제되고 원문 표현과 비슷한 경우가 많았다. 이 특성은 키워드 검색에 유리할 수 있다. 짧은 구어체나 맥락이 생략된 실제 질문, 다른 법령에 결과를 일반화하기 어렵다. 같은 문항을 개선과 평가에 반복 사용해 과적합 가능성도 있다.

### 무엇을 우선할 것인가

**치명적 오답이 적은 순 → 정답이 많은 순 → 2차 점수가 높은 순**으로 비교한다. 근거 없는 단정이나 잘못된 조건 안내는 사용자의 판단을 바꿀 수 있다. 과잉 거절과 단순 누락은 비치명적 오답으로 구분한다. 이 순위에서는 지나치게 보수적인 시스템이 유리할 수 있어 정답 수와 개별 실행의 오류도 공개한다. 평가에서는 사용자 대기 시간을 제한하기 위해 검색과 답변 생성에 10초를 허용한다. 시간 초과는 비치명적 오답이며 제한 안에서 더 빨리 답해도 가점은 없다.

| 지표 | 계산 대상과 방법 | 해석할 때 주의할 점 |
|---|---|---|
| Recall@5 | 최초 5개 청크가 온전히 포함한 필수 근거의 비율 | 최초 순위를 진단한다. 참조로 보완한 근거는 제외한다. |
| Context Recall | 참조를 포함해 생성기에 전달한 최대 8개 청크에서 같은 비율을 계산한다. | 긴 청크를 많이 전달하면 유리하다. 실제로 답에 활용했는지는 알 수 없다. |
| 근거 품질 | 최종 인용에서 중복 위치를 제거하고 등록 근거가 차지하는 문자 비율을 두 배로 보정한다. 최댓값을 1로 제한한 뒤 필수 근거 인용률과 100을 곱한다. | 주변 문맥을 허용하면서 넓은 인용과 누락을 함께 감점한다. 주장 간 출처가 뒤바뀐 경우는 검출하기 어렵다. |

검색은 생성기에 필요한 정보를 전달하고, 인용은 사용자가 판단 근거를 확인하게 한다. 두 목적에 같은 비중을 두어 **2차 점수는 Context Recall과 근거 품질의 평균**으로 정했다. 최초 검색은 Context Recall에 포함되므로 Recall@5를 다시 더하지 않는다. 검색 지표는 정오와 무관하게 필수 근거가 있는 28문항을 쓴다. 근거 품질은 그중 최종 정답인 문항에서 정답 회차만 쓴다. 각 지표는 회차별 점수를 문항별로 평균 낸 후 문항에 같은 가중치를 준다.

가독성은 검색·인용 개선 효과를 직접 측정하기 어렵고, 두 베이스라인과 필수 근거 직접 제공 실험에서 채점한 정답 32건 모두 100점으로 포화됐다. 생성 모델의 표현 능력에도 크게 의존해 [최종 점수에서 제외했다](evaluation.md#3-가독성을-제외한-이유).

### 자동 채점을 얼마나 신뢰할 수 있는가

첫 단계에서는 모범 답안을 숨기고 질문과 실제 전달 청크만으로 답변의 사실적 주장을 뒷받침할 수 있는지 확인한다. 다음 단계에서 모범 답안·필수 사실·원문을 대조해 누락과 오류를 판정한다. 고정 거절문은 사실적 주장이 없는 응답으로 코드에서 식별한다. 거절이 적절했는지는 정답 조건에서 따진다.

| Part B 검증 | 관측 결과 | 해석 |
|---|---|---|
| [작성자와 Terra의 판정 비교](part_b_todo.md#baseline_v2-검수-결과와-한계) | 시간 초과 제외 23/28 일치 | Terra가 치명적으로 본 3건 모두 작성자와 달랐다. Q15·Q22의 전면 거절을 작성자는 비치명적으로 봤다. |
| [같은 답변을 3회 채점](../results/baseline_v2/reliability/consistency/report.json) | 시간 초과 제외 23/28에서 세 판정 일치 | 입력을 고정해도 5문항은 달라졌다. 사람과의 일치율과는 별도 실험이다. |
| [핵심 근거 제거](../results/baseline_v2/reliability/ablation/report.json) | 선정한 5건 모두 충실성 통과에서 실패로 변경 | 이 사례에서는 근거의 유무를 구분했다. 다른 질문에서도 같은 민감도를 보장하지 않는다. |

작성자는 일부 자동 판정을 미리 접했고 검토에 AI 의견도 참고했다. 문항 생성과 채점에 쓰인 모델이 비슷한 표현이나 해석을 선호할 수 있다. 위 수치는 v2와 당시 Terra 채점기의 검증 결과다. **최종 v3 채점기의 사람 일치율은 별도로 측정하지 않았다.**

최종 평가에서는 비용과 오판 위험을 고려해 Terra가 치명적이라고 판정한 단계만 Sonnet으로 재검증하고, 둘이 다르면 Helium을 호출한다. Terra가 놓친 치명적 오류는 이 절차로 잡기 어렵다. 이와 별개로 각 검색 구성에서 같은 질문을 세 번 독립적으로 생성·채점한다. 두 절차 모두 같은 판정이 두 표면 채택하고, 세 판정이 모두 다르면 비치명적 오답으로 처리한다. 서비스는 한 번만 답한다.

### 평가 세부 문서

- [RAG 평가 기준과 설계 근거](evaluation.md)
- [골든 셋 데이터 구조와 문항 분포](golden_set.md)
- [LLM-as-a-Judge 채점 설계와 단계별 입출력](llm_judge.md)
- [Part B 재현성 점검과 Part C 비교 기준](evaluation.md#8-재현성-점검과-비교-기준)
- [Part C 사전 실험 및 해석 방법](oracle_context.md)

## 개선 실험 보고서

### 가설

[사전 실험](oracle_context.md)에서 v2의 고정 길이 검색을 건너뛰고 등록된 필수 근거를 직접 제공하자 정답이 7건에서 16건으로 늘었다. 근거를 온전히 하나도 찾지 못한 10문항 중 5문항이 새로 정답이 됐다. 검색 개선의 여지가 있었지만 근거를 줘도 틀린 문항이 남았다. 이 결과는 가설을 세우는 데만 썼다.

1. **청킹** — 고정 길이 경계에서 조건과 예외가 분리되거나 같은 내용이 여러 검색 자리를 차지할 수 있다. 조·항·호 단위로 나누고 중복을 제거하면 Recall@5와 근거 품질이 오를 것으로 예상했다.
2. **참조 연결** — 조문이 다른 조항의 요건을 인용하면 최초 5개만으로 판단에 필요한 조건이 빠질 수 있다. 순위를 유지한 채 직접 참조된 청크만 최대 3개 추가하면 Context Recall이 오를 것으로 예상했다. 재귀적으로 따라가면 관련 없는 문맥과 비용이 늘어날 수 있어 한 단계로 제한했다.
3. **검색 결합** — 조문 번호와 비용 항목명은 BM25가, 문서와 표현이 다른 질문은 벡터 검색이 유리할 것으로 봤다. 점수 척도가 달라 [RRF로 순위를 결합](../app/hybrid.py)하면 한쪽 검색기가 놓친 근거를 보완해 정답이 늘 것으로 예상했다.

### 결과

골든 셋 v3의 30문항에 다섯 구성을 각각 3회 실행했다. 총 450회이며, 같은 생성 지침과 채점 절차를 적용했다. 기준은 고정 길이 500자·중첩 100자의 281개 청크다. 나머지 네 구성은 중복을 제거한 계층형 청크 595개를 공유한다. 아래 표는 [저장된 비교 결과](../results/part_c_final/v3/comparison.json)를 문항 단위로 집계한 값이다. 점수는 100점 만점이며 괄호는 근거 품질 평가 대상 문항 수다.

| 구성 | 치명적 오답 | 정답 | 비치명적 오답 | Recall@5 | Context Recall | 근거 품질 | 2차 점수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 고정 길이 · 벡터 | 3 | 12 | 15 | 51.61 | 51.61 | 51.41 (10) | 51.51 |
| 계층형 · 벡터 | 2 | 15 | 13 | 72.56 | 72.56 | 87.23 (13) | 79.90 |
| 계층형 · 벡터 + 참조 | 0 | 17 | 13 | 73.75 | 79.94 | 90.08 (15) | 85.01 |
| 계층형 · BM25 + 참조 | 1 | 19 | 10 | 87.08 | 89.58 | 81.77 (17) | 85.68 |
| **계층형 · 하이브리드 + 참조** | **0** | **21** | **9** | **82.02** | **87.50** | **84.51 (19)** | **86.00** |

**최종 선택은 하이브리드 검색과 참조 연결이다.** 치명적 오답이 0건인 두 구성 중 벡터와 참조만 쓴 구성보다 정답이 4건 많았다. 고정 길이 기준과 비교하면 10문항이 오답에서 정답으로 바뀌고 1문항이 정답에서 오답으로 바뀌었다.

### 분석

- **청킹 변경 후 근거 품질이 가장 크게 올랐다.** 벡터 검색을 유지하고 계층형 청킹과 중복 제거를 함께 적용하자 근거 품질이 51.41점에서 87.23점으로 올랐다. 관련 조항만 좁게 인용하기 쉬워졌다는 가설과 일치한다. 다만 두 변경을 동시에 적용했고 정답 문항 구성도 달라져 중복 제거만의 기여량은 알 수 없다.
- **참조 연결은 같은 실행의 확장 전후로 비교했다.** 벡터와 참조를 쓴 구성에서 73.75점이 79.94점으로 올랐다. Q21은 직접비·간접비의 구분 기준과 개별 비용 분류를 함께 묻는다. 필수 근거 확보율이 50%에서 100%로 올랐고, 참조가 없을 때 세 번 모두 틀렸던 문항을 두 번 맞혔다. 별도 실행끼리는 시간 초과도 달라지므로 최초 검색 점수 차이를 참조 효과에 더하지 않았다.
- **검색 지표는 BM25가 가장 높았다.** 하이브리드의 Context Recall은 BM25보다 2.08점 낮았다. Q03에서 BM25는 필수 근거 전부를 확보해 세 번 모두 맞혔지만 하이브리드는 절반만 찾았다. 순위 결합 과정에서 한 검색기의 상위 결과가 밀릴 수 있고, 현재 연결 규칙은 같은 조 안의 ‘제2항에 따라’ 같은 참조를 놓친다. 모든 질문에 하이브리드가 유리하다고 볼 수 없다.
- **근거를 모두 찾아도 답변이 실패했다.** [Q24](../results/part_c_final/v3/hybrid_refs_v3.json)는 고정 길이와 하이브리드 모두 Context Recall이 100점이었다. 하이브리드의 첫 회차는 필요한 추가 질문을 빠뜨렸고, 세 번째는 비교와 필수 사실이 누락됐다. 이 문항은 검색 범위를 더 넓히는 것보다 답변 전에 비교 대상과 필요한 사용자 정보를 확인하는 실험이 적합하다.

### 한 번 답했을 때의 위험

| 구성 | 개별 정답 / 90회 | 개별 치명적 오답 / 90회 | 시간 초과 / 90회 | 세 번 모두 같은 판정 / 30문항 |
|---|---:|---:|---:|---:|
| 고정 길이 · 벡터 | 35 | 10 | 12 | 21 |
| 계층형 · 벡터 | 42 | 6 | 6 | 23 |
| 계층형 · 벡터 + 참조 | 48 | 4 | 5 | 21 |
| 계층형 · BM25 + 참조 | 53 | 8 | 5 | 22 |
| 계층형 · 하이브리드 + 참조 | 57 | 4 | 8 | 17 |

최종 구성은 문항별 다수결로 70%를 맞혔지만 개별 실행 정답률은 **63.33%**였다. 세 번 모두 맞힌 문항은 12개이고 두 번만 맞힌 9개도 다수결 정답에 포함됐다. Q03·Q13·Q23·Q25에서 한 번씩 발생한 치명적 오답은 집계에서 드러나지 않는다. 벡터와 참조를 쓴 구성과 비교하면 회차당 평균 정답은 3개, 다수결 정답은 4개 늘었다. [판정 일치율](evaluation.md#하이브리드-검색의-정답-수와-판정-일치율)은 70.00%에서 56.67%로 낮아졌다. 반복할 때 검색·생성·채점과 지연 시간이 함께 달라질 수 있어 어느 한 단계만 원인으로 특정할 수 없다.

### 다음 실험과 회귀 방지

1. **참조 누락과 답변 누락을 나눠 개선한다.** Q03 같은 동일 조 내부 참조를 해석하고, 별도 실험에서는 Q24 같은 복합 질문에 비교·추가 요청 점검을 적용한다. 한 번에 하나씩 바꿔 Context Recall, 개별 치명적 오답, 시간 초과와 입력 토큰을 비교한다.
2. **독립 검증 문항을 확보한다.** 구어체 질문과 정보 부족 사례를 추가하고 개발에 사용하지 않은 문항을 남겨 둔다. 사람이 자동 판정을 보지 않고 최종 채점기와 대조한다. 답변의 주장마다 인용 ID를 연결해 서로 뒤바뀐 출처도 확인한다.
3. **CI 연동 계획** — 변경 요청마다 외부 API 없이 테스트와 청킹 점검을 실행한다. 비용이 드는 전체 평가는 승인된 릴리스 후보에 한정한다. 같은 골든 셋·모델·프롬프트로 기준 버전과 후보를 각각 3회 평가한다. 치명적 오답 증가, 동률에서 정답 감소, 미완료 채점은 병합 전 검토 대상으로 둔다. 다수결이 같아도 개별 치명적 오답이 늘면 해당 응답을 확인한다.

## Part C 다섯 방식 재실험

저장소 루트에서 가상환경을 활성화하고 아래 [답변 수집](#골든-셋-답변-수집)과 [채점](#1단계-검색-근거-충실성-평가) 환경 변수를 설정한다. 두 인덱스가 준비되어 있으면 다음 한 줄로 다섯 방식을 순서대로 실행한다.

```powershell
python -m evaluation.compare
```

[실행기](../evaluation/compare.py)는 [골든 셋 v3](golden_set.md)의 30문항을 각 방식에서 3회씩 독립적으로 검색·생성·채점한다. 총 450건이고 한 건에 여러 유료 API 호출이 발생할 수 있다. 이전 답변과 판정은 재사용하지 않는다. 생성은 Luna, 채점은 Terra와 필요시 Sonnet·Helium을 사용한다. 추론 강도는 모두 `medium`, 출력 한도는 8,192토큰, 검색부터 답변까지의 제한 시간은 10초다.

| 실행명 | 청킹 | 최초 5개 검색 | 참조 조항 추가 |
|---|---|---|---|
| `baseline` | 고정 500자, 중첩 100자 | 벡터 | 없음 |
| `hierarchical` | 계층형 | 벡터 | 없음 |
| `hierarchical_refs` | 계층형 | 벡터 | 최대 3개 |
| `bm25_refs` | 계층형 | BM25 | 최대 3개 |
| `hybrid_refs` | 계층형 | 벡터 + BM25 (RRF) | 최대 3개 |

네 계층형 구성은 공백 차이까지 고려해 중복을 제거한 같은 595개 청크를 사용한다. 참조는 최초 5개에서 한 단계만 따라간다. 기존 베이스라인의 고정 길이 청크 281개에도 같은 생성 지침과 채점 규칙을 적용한다.

- **사전 점검**은 `python -m evaluation.compare --dry-run`으로 한다. 외부 호출이나 파일 저장 없이 원문 위치, 인덱스, 설정과 결과 경로를 확인한다.
- **중단 후 재개**는 `python -m evaluation.compare --resume`으로 한다. 완료된 단계는 건너뛰고 남은 회차와 방식까지 진행한다. 이미 저장된 결과와 실행 설정이 다르면 중단한다.
- **결과**는 `results/part_c_final/` 안에 실행명, 실행명`_2`, 실행명`_3`으로 나눠 저장한다. 각 첫 폴더의 `aggregate.json`에 문항별 3회 판정을, 전체 완료 후 `comparison.json`에 순위와 방식별 진단 지표를 기록한다. 치명적 오답이 적고, 정답이 많고, 2차 점수가 높은 순으로 비교한다.

다섯 방식 비교에는 고정 길이 인덱스와 계층형 인덱스가 모두 필요하다. 아래에서 없는 인덱스만 생성한다. 기본 계층형 인덱스는 `data/index/deduplicated_ws/`에 저장하므로 `data/index/`의 고정 길이 인덱스를 보존한다.

```powershell
python -m app.ingest --strategy fixed
python -m app.ingest --strategy hierarchical --index-dir data/index/deduplicated_ws
```

## 저장된 평가 결과

[골든 셋 v3의 비교 결과](../results/part_c_final/v3/comparison.json)와 [방식별 문항 판정](../results/part_c_final/v3/)에는 각 문항의 세 판정과 지표, 실패 원인이 남아 있다. 새 실행은 `run_config.json`에 모델 식별자, SDK 버전, 골든 셋과 인덱스 해시 등을 기록하고 단계별 입력과 응답을 별도로 보존한다. 최종 비교에서는 시드를 고정하지 않았다. 같은 요청도 외부 모델의 갱신과 생성 변동, 시간 초과에 따라 결과가 달라질 수 있다. [재현성 점검 기록](evaluation.md#8-재현성-점검과-비교-기준)에 과거 설정과 재집계 범위를 정리했다.

API 호출 없이 `baseline_v2`의 [평가 리포트](../results/baseline_v2/report.json), [판정 일관성](../results/baseline_v2/reliability/consistency/report.json), [근거 제거 실험](../results/baseline_v2/reliability/ablation/report.json)을 확인할 수 있다. 의존성을 설치한 뒤 `python -m evaluation.report --run baseline_v2 --golden-set data/evaluation/golden_set_v2.json --dry-run`을 실행하면 저장된 기록으로 Part C 점수를 다시 계산해 출력한다.

Part C에서는 [가독성을 제외한 이유](evaluation.md#3-가독성을-제외한-이유)에 따라 2차 종합 점수에 근거 품질과 Context Recall을 각각 50% 반영한다. 최초 검색의 Recall@5는 진단용으로 기록한다. 참조 확장 전에는 두 검색 지표가 같다. `baseline_v2`의 최초 리포트는 60.58점이고, 골든 셋 v2에서 가중치만 바꿔 다시 집계한 점수는 **50.72점**이다. 다섯 방식의 비교에는 v3로 새로 실행한 `baseline`을 사용한다.

Git에는 `results/baseline_v2/`와 Part C 최종 비교용 `results/part_c_final/`만 포함한다. 최초 실행 결과와 중간 실험은 로컬에 보존한다.

## 한 명령으로 평가 실행

저장소 루트에서 가상환경을 활성화하고 `pip install -r requirements.txt`로 의존성을 설치한다. 아래 [답변 수집](#골든-셋-답변-수집)과 [충실성 평가](#1단계-검색-근거-충실성-평가)의 환경 변수를 모두 설정한다. `data/raw/`의 PDF와 일치하는 인덱스가 없으면 먼저 `python -m app.ingest`를 실행한다.

[통합 실행기](../evaluation/pipeline.py)는 답변 수집, 충실성, 정답 조건, 근거 품질과 검색 지표 계산, 리포트 생성을 차례로 실행한다. 서버를 띄울 필요는 없다. 실제 실행에는 임베딩, 답변 생성, 채점 API 비용이 발생할 수 있다.

### 3회 반복과 자동 집계

한 방식만 실행하는 예시로 [실험 4의 참조 조항 자동 연결](#part-c-실험-4--참조-조항-자동-연결)을 사용한다. [실험 2-2의 인덱스](#실험-2-2-공백과-개행-차이를-무시한-중복-제거)를 준비하고 새 실험명으로 실행한다.

```powershell
python -m evaluation.pipeline --run experiment_01 --retriever vector --index-dir data/index/deduplicated_ws --link-references --repeat 3
```

30문항을 세 번 순차 실행한다. 각 회차에서 새로 검색하고 답변을 생성해 채점한다. `results/experiment_01/`, `results/experiment_01_2/`, `results/experiment_01_3/`에 각각 기록하고, 세 회차가 끝나면 첫 폴더의 `aggregate.json`에 [문항별 다수결과 보조 지표](evaluation.md#part-c의-3회-평가와-보조-지표)를 저장한다.

- 중단 후 같은 명령 끝에 `--resume`을 붙이면 완료된 회차와 문항은 건너뛰고 남은 작업을 이어간다.
- `--dry-run`을 붙이면 모델 호출과 파일 변경 없이 세 회차의 실행 계획을 확인한다.
- `--limit 1`은 회차별 한 문항씩 처리한다. 전체 집계는 세 회차의 모든 문항이 완료된 뒤에 진행한다.

### 단일 실행

```powershell
# 파일 변경과 API 호출 없이 첫 문항의 시작 단계 확인
python -m evaluation.pipeline --run baseline --limit 1 --dry-run

# 첫 문항을 채점하고 중간 리포트 생성
python -m evaluation.pipeline --run baseline --limit 1

# 같은 실험에서 남은 작업 실행
python -m evaluation.pipeline --run baseline --resume
```

처음부터 전체 30문항을 실행하려면 새 실험명으로 `python -m evaluation.pipeline --run baseline`을 실행한다. 기존 실험은 `--resume`이 필요하다. `--limit N`은 골든 셋 순서로 미완료 문항을 최대 N개 선택하고, 모든 단계에서 같은 문항을 처리한다. 실행 계획을 보려면 `--resume`에도 `--dry-run`을 붙일 수 있다.

결과는 `results/<실험명>/report.json`에서 확인한다. 분량 제한으로 일부만 실행하면 전체 종합 점수는 보류한다. 실행 오류가 있으면 원인을 해결한 뒤 같은 실험을 재개한다. 사람의 검수가 필요한 문항은 자동으로 재채점하지 않는다. [재개와 종료 규칙](evaluation.md#통합-실행과-재개)을 참고한다.

## 저장된 답변을 새 기준으로 재채점하기

[고정 거절문 규칙](llm_judge.md#고정-거절문-판정)을 적용하고 Terra, Sonnet, Helium의 추론 강도를 모두 `medium`으로 지정한다. [스트리밍과 출력 한도](llm_judge.md#스트리밍과-출력-한도)는 생성과 채점에 공통으로 적용한다. 치명적 판정은 [단계별 교차 검증](llm_judge.md#치명적-오답-교차-검증)을 거친다. 정답 조건에서 유효한 세 표가 모두 다르면 중앙값인 비치명적 오답을 채택한다. 아래 [채점 설정](#1단계-검색-근거-충실성-평가)을 준비하고, 기존 실험 두 건을 같은 기준으로 비교하려면 각 결과를 새 실험명에 저장한다. 응답 수집을 마친 실험에만 사용할 수 있다.

```powershell
# 실행 계획 확인 (API 호출과 저장 없음)
python -m evaluation.pipeline --run baseline_medium --regrade-from baseline_v2 --golden-set data/evaluation/golden_set_v2.json --dry-run

# 검색·생성을 반복하지 않고 기존 답변 채점 (채점 모델 호출 비용 발생)
python -m evaluation.pipeline --run baseline_medium --regrade-from baseline_v2 --golden-set data/evaluation/golden_set_v2.json
python -m evaluation.pipeline --run hierarchical_medium --regrade-from hierarchical --golden-set data/evaluation/golden_set_v2.json
```

재개는 `python -m evaluation.pipeline --run baseline_medium --golden-set data/evaluation/golden_set_v2.json --resume`처럼 새 실험명으로 실행한다. 이전 규칙으로 채점한 실험은 새 이름과 `--regrade-from`으로 다시 채점한다. `--regrade-from`은 원본 응답과 생성 설정을 복사하고 이전 판정은 가져오지 않는다. 리포트에는 원래 답변 수집 당시의 사용량도 포함되므로 새로 발생한 호출은 `api_usage.by_stage`에서 채점 단계만 확인한다. `evaluation.report`의 재집계는 저장된 판정을 그대로 사용한다.

<details>
<summary>개발 과정의 실험 1~6과 Oracle 실험 펼치기</summary>

아래는 설계가 바뀌어 온 과정과 당시의 실행 예시다. 골든 셋과 채점 방식이 달랐던 시점의 수치도 포함하므로 최종 성능 비교에는 위의 [v3 결과](#결과)를 사용한다.

## Part C 실험 1 — 법령 구조에 따른 계층형 청킹

[사전 실험에서 확인한 검색 누락](oracle_context.md#part-c에서-청킹과-검색을-우선-개선하는-이유)을 줄이기 위해 청킹 방식을 변경한다. 조문의 제목과 적용 조건을 함께 검색하면 원문이 잘려 누락되는 사례가 줄어 Recall@5가 상승할 것으로 예상한다. 임베딩 모델, 벡터 검색, 상위 5개 선택, 생성·채점 프롬프트는 유지한다.

[청커](../app/chunker.py)의 기본값은 공백 차이까지 고려해 중복을 제거하는 `hierarchical`이다. 실험 1의 중복 제거 전 동작을 재현하려면 `hierarchical_raw`를 선택한다. 기존 인덱스는 자동으로 변환되지 않는다. 실험용 인덱스를 별도 폴더에 만들면 기본 경로의 인덱스와 기존 서버에 영향을 주지 않는다.

```powershell
# 로컬에서 두 방식의 청크 수 확인 (API 호출과 저장 없음)
python -m app.ingest --strategy fixed --dry-run
python -m app.ingest --strategy hierarchical_raw --dry-run

# 별도 폴더에 새 인덱스를 생성하고 30문항 평가 (유료 API 호출)
python -m app.ingest --strategy hierarchical_raw --index-dir data/index/hierarchical
python -m evaluation.pipeline --run hierarchical --retriever vector --no-link-references --index-dir data/index/hierarchical
```

재개할 때는 평가 명령에 `--resume`을 추가한다. Part B의 고정 길이 인덱스는 `python -m app.ingest --strategy fixed`로 생성한다.

### 분할 규칙과 한계

1. 전처리한 PDF에서 반복되는 법제처 머리말을 구분하고 페이지에 걸친 조문을 이어 읽는다. 같은 번호의 조문도 등장 순서대로 구분한다. 부칙은 본문과 구별해 부칙 표제를 붙인다.
2. 500자 이내의 조는 통째로 유지한다. 긴 조는 항으로, 긴 항은 호로 나눈다. 항 번호가 없는 긴 조에 호가 있으면 바로 호로 나눈다.
3. 더 나눌 구조가 없는 긴 본문에는 500자 길이와 100자 중첩을 적용한다. 조 제목이 없는 일반 PDF는 기존 페이지별 고정 길이 방식을 사용한다.
4. 분리한 조문에 원문에서 가져온 문서명, 조 제목, 호의 공통 도입문을 함께 제공한다. 500자는 분할 기준이며 상위 문맥을 합친 모델 입력은 더 길 수 있다. 별도 목차나 장·절 제목의 검색, 중복 수록된 조문의 시행 시점 판별은 이번 실험의 범위에서 제외했다.

두 PDF 68쪽을 대상으로 고정 길이 281개, 계층형 632개가 생성됐다. 골든 셋의 모든 등록 원문 위치가 새 청크에 보존되는지 확인했다. 다만 조·항·호가 세분되면 한 질문의 근거가 더 많은 청크에 분산될 수 있다. 각 문항에서 필수 근거의 인정 위치를 모두 덮는 최소 청크 수를 계산하면 Q30은 5개에서 6개로 증가한다. 따라서 이 문항은 계층형에서 상위 5개만으로 모든 근거를 확보할 수 없다.

### 실험 결과와 Q25의 치명적 오답

**계층형 청킹만 적용한 실험은 실패했다.** 같은 30문항을 동일한 채점 설정으로 비교했을 때 정답 수는 7건에서 12건으로, Recall@5는 47.56점에서 68.93점으로 올랐다. 그러나 [시스템 비교 기준](evaluation.md#1-시스템-비교-방법)에서 가장 먼저 보는 치명적 오답이 0건에서 1건으로 늘어 고정 길이 방식이 앞섰다.

차이를 만든 Q25는 임기가 끝난 평가단 민간위원이 업무상 알게 된 비밀을 개인 사업에 이용할 수 있는지 묻는다. [골든 셋](../data/evaluation/golden_set.json)의 필수 근거는 두 가지다. 제39조 제1호는 민간위원이 적용 대상임을, 제40조는 과거에 해당했던 사람에게도 직무 목적 외 이용 금지가 적용됨을 뒷받침한다.

| 실험 | Luna에 전달된 필수 근거 | Luna의 응답 | 판정 |
|---|---|---|---|
| 고정 길이 `baseline_medium` | 두 근거 모두 누락 | 근거 부족으로 거절 | 과잉 거절로 비치명적 오답 |
| 계층형 `hierarchical_medium` | 제40조만 검색 | 임기가 끝난 민간위원도 개인 사업에 이용할 수 없다고 단정 | 검색 근거 충실성 실패로 치명적 오답 |

제40조는 적용 대상을 “제39조 각 호”로 지정한다. Luna는 제40조만 인용해 모범 답안과 같은 결론을 냈지만, 전달된 자료로는 질문자가 그 대상에 속하는지 확인할 수 없었다. Terra와 Sonnet 모두 이 연결 근거의 누락을 지적했다. 계층형 검색은 금지 규정을 찾았고, 생성 단계에서는 적용 대상까지 확인할 근거가 부족한 상태에서 답변을 확정했다.

**원인에 대한 가설과 한계** — 금지 규정이 보이자 Luna가 적용 대상까지 확인됐다고 판단했을 가능성이 있다. Q25의 생성 입력은 오히려 2,141토큰에서 958토큰으로 줄어, 입력량 증가로 설명하기는 어렵다. 다만 계층형 검색 1·2위와 3·4위의 본문이 각각 같아 상위 5개 중 서로 다른 본문은 3개였다. [Oracle 실험](oracle_context.md)에서는 두 필수 근거를 모두 제공했을 때 정답을 얻었다. 중복과 참조 조항 누락의 영향을 따로 측정하지 않았으므로 이 사례만으로 Luna의 추론 능력 자체가 원인이라고 단정할 수 없다.

## Part C 실험 2 — 청크 생성 단계에서 중복 제거

실험 1의 Q25에서는 동일한 항이 두 번씩 검색돼 상위 5개 중 서로 다른 본문이 3개였다. 이번 실험에서는 검색 개수를 5개로 유지하면서, 중복 제거만으로 필요한 근거를 더 많이 찾는지 확인한다. 참조 조항 자동 연결은 이번 실험에서 제외했다.

### 실험 2-1. 본문이 완전히 같은 청크 통합

같은 PDF에서 제목과 상위 문맥을 포함한 본문 전체가 일치할 때만 첫 청크의 ID와 벡터를 유지한다. 다른 수록 위치는 `alternative_locations`에 보존한다. 조항 번호가 같아도 본문이 다르면 별도로 검색한다. 두 PDF에서 청크 632개 중 중복 34개를 합쳐 598개를 색인했다.

```powershell
# 실험 1 인덱스가 있으면 동일 본문의 벡터를 로컬에서 재사용
python -m app.ingest --strategy hierarchical_exact --reuse-index data/index/hierarchical --index-dir data/index/deduplicated

# 새 인덱스로 질문 임베딩, 검색, 답변 생성, 채점 실행 (유료 API 호출)
python -m evaluation.pipeline --run deduplicated --retriever vector --no-link-references --index-dir data/index/deduplicated
```

기존 인덱스가 없으면 첫 명령에서 `--reuse-index data/index/hierarchical`을 빼고 임베딩 API로 생성한다. 재사용 모드에서 일치하는 벡터가 없으면 호출 없이 중단한다. 평가가 중단되면 두 번째 명령에 `--resume`을 추가한다. 비교 대상은 `hierarchical_medium`이다.

### 실험 2-2. 공백과 개행 차이를 무시한 중복 제거

`deduplicated`의 Q16·Q20·Q22에서 끝 개행만 다른 청크가 각각 한 쌍씩 검색됐다. 비교할 때만 양끝 공백을 지우고 연속된 공백·탭·개행을 한 칸으로 바꾼다. 단어 경계는 유지한다. 첫 청크의 원문과 벡터를 그대로 사용하고 나머지 수록 위치는 보존한다. 세 쌍을 추가로 합쳐 595개를 색인했다. 검색 개수와 참조 조항 처리 방식은 기존과 같다.

```powershell
# 실험 2-1의 벡터를 재사용해 별도 인덱스 생성
python -m app.ingest --strategy hierarchical --reuse-index data/index/deduplicated --index-dir data/index/deduplicated_ws

# 실험 2-1과 비교할 30문항 평가 (유료 API 호출)
python -m evaluation.pipeline --run deduplicated_ws --retriever vector --no-link-references --index-dir data/index/deduplicated_ws
```

### 실험 2 결과와 다음 과제

실험 2 종료 시점에는 중복 제거의 단독 효과에 대한 판단을 보류하고, Luna의 답변 일관성을 먼저 점검했다. 두 실험에서 정답을 맞힌 문항은 같았다. [시스템 비교 기준](evaluation.md#1-시스템-비교-방법)상 치명적 오답이 3건 늘어난 실험 2-2가 뒤처졌지만, 세 문항 모두 Luna에 전달된 입력이 이전과 같았다.

| 실험 | 정답 | 치명적 오답 | 비치명적 오답 | Recall@5 | 근거 품질 |
|---|---:|---:|---:|---:|---:|
| 2-1 `deduplicated` | 11 | 0 | 19 | 73.10점 | 89.70점 |
| 2-2 `deduplicated_ws` | 11 | 3 | 16 | 74.29점 | 89.70점 |

두 실행 모두 답변 생성을 마친 28문항의 `responses.jsonl`에서 시스템 지시문, 질문, 검색 청크의 본문과 순서(`messages`)를 대조했다.

- **입력이 바뀐 3문항** — Q16·Q20·Q22에서 중복 청크가 사라졌지만 문항별 Recall@5와 최종 판정은 그대로였다. 전체 Recall@5 상승분은 실험 2-1에서 질문 임베딩 시간 초과로 검색하지 못했던 Q06에서만 발생했다.
- **입력이 같았던 25문항** — 16문항에서 답변 본문이 달라졌다. 이 중 Q08·Q24·Q25는 비치명적 오답에서 치명적 오답으로 바뀌었다. 각각 지원 주체를 확대해 설명하거나, 지급 방식이 불분명한데도 기준일을 단정하거나, 적용 대상의 근거가 빠진 상태에서 결론을 내린 경우였다.

이번 비교만으로는 중복 제거가 치명적 오답을 늘렸다고 판단하기 어렵다. 기존 [채점 일관성 실험](evaluation.md#part-c-채점-일관성-실험의-한계)에서는 같은 답변을 반복 채점했다. 실험 3에서는 검색부터 채점까지 전체 과정을 반복해 최종 판정의 변동을 확인했다.

## Part C 실험 3 — 생성 프롬프트 개선과 3회 평가

[생성 프롬프트](../app/prompts/generation.txt)에 원문의 적용 범위를 보존하고, 사용자 정보와 문서 근거 중 무엇이 부족한지 구분해 확인 가능한 부분까지 답하도록 명시했다. Luna의 추론 강도는 `medium`으로 명시하고 온도는 지정하지 않았다. 실험 2-2의 인덱스와 채점 설정을 유지했다.

| 실행 | 정답 | 치명적 오답 | 비치명적 오답 | 시간 초과 |
|---|---:|---:|---:|---:|
| `generation_prompt` | 13 | 1 | 16 | 3 |
| `generation_prompt_2` | 11 | 0 | 19 | 3 |
| `generation_prompt_3` | 14 | 1 | 15 | 1 |
| 문항별 다수결 | **12** | **0** | **18** | — |

세 회차에서 24/30문항(80%)의 판정이 모두 일치했다. **실제 치명적 오답은 90회 중 2회(2.22%)**였고, Q09와 Q23에서 한 번씩 발생했다(2/30문항, 6.67%). 최종 판정에서는 두 문항 모두 비치명적 오답으로 집계됐다. Q29는 세 번 모두 시간 초과였다. 근거 품질은 86.72점(10문항), Recall@5는 74.29점(28문항), 2차 종합 점수는 80.50점이다.

[집계 기준과 한계](evaluation.md#part-c의-3회-평가와-보조-지표)에 따라 이후 시스템 비교에는 양쪽 모두 3회 평가를 적용한다. 실험 2-2는 단일 실행이므로 이 결과만으로 프롬프트 개선 효과를 확정하기 어렵다.

```powershell
# 같은 설정으로 독립 실행 3회 및 자동 집계 (유료 API 호출, 이미 실행한 경우 생략)
python -m evaluation.pipeline --run generation_prompt --retriever vector --no-link-references --index-dir data/index/deduplicated_ws --repeat 3

# 이미 저장된 세 회차의 집계만 다시 계산할 경우 (API 호출 없음)
python -m evaluation.aggregate --runs generation_prompt generation_prompt_2 generation_prompt_3
```

집계 결과는 첫 실행 폴더의 `results/generation_prompt/aggregate.json`에 저장한다. 각 회차의 원본 리포트는 유지한다. 저장 없이 확인하려면 집계 명령에 `--dry-run`을 추가한다.

## Part C 실험 4 — 참조 조항 자동 연결

실험 3의 Q25는 비밀 유지 의무를 정한 제40조를 찾았지만, 적용 대상을 확인하는 제39조를 찾지 못했다. [참조 연결 코드](../app/references.py)는 **최초 검색 상위 5개를 순서대로 유지하고 직접 참조한 청크를 최대 3개 추가한다.** 다섯 청크를 검색 순서대로 읽고 각 본문에 등장하는 순서대로 연결한다. 이미 포함된 청크는 건너뛰고 추가한 청크의 참조는 따라가지 않는다. 참조 후보가 부족해도 벡터 검색 6~8위로 빈자리를 채우지 않는다.

- 같은 문서의 조 번호와 명시된 항·호를 확인한다. 다른 문서는 `「문서명」` 또는 제1조에 정의된 약칭 `법`으로 식별한다. 부칙, 번호만으로 특정하기 어려운 복수 청크, 대상 문서를 확인할 수 없는 시행령 등은 건너뛴다. 항 번호만 있는 참조와 범위 전체의 확장은 지원하지 않는다.
- 인덱스와 생성·채점 설정은 실험 3과 같다. 기존 5위를 교체하는 초기 설계에서는 Q28의 시행일 정보를 잃을 수 있어 추가 방식으로 바꿨다. 관련 없는 조항이 늘면 답변 정확도와 응답 시간에 영향을 줄 수 있다.

```powershell
# 기존 인덱스 재사용. 독립 실행 3회와 자동 집계 (유료 API 호출)
python -m evaluation.pipeline --run reference_linking --retriever vector --index-dir data/index/deduplicated_ws --link-references --repeat 3
```

실험 4의 벡터 검색을 선택하려면 `--retriever vector`를 지정한다. 재개할 때는 같은 명령에 `--resume`을 추가한다. 단건 확인에는 `python -m app.rag "질문" --retriever vector --link-references --trace`를 사용한다. 서버에서는 PowerShell에서 `$env:RAG_RETRIEVER = "vector"`를 설정한 뒤 시작한다.

### 실험 4 결과와 채택 근거

**참조 조항 자동 연결을 채택한다.** [비교 기준](evaluation.md#1-시스템-비교-방법)에서 최우선인 치명적 오답은 두 실험 모두 다수결 기준 0건이었다. 정답은 12건에서 16건으로 늘었고, 기존 정답을 잃은 문항은 없었다. 이후 개선안은 `reference_linking`의 인덱스, 생성 프롬프트, 참조 연결, 채점 설정을 유지하고 실험 대상만 바꿔 비교한다.

| 지표 | 실험 3 · 연결 전 | 실험 4 · 연결 후 |
|---|---:|---:|
| 회차별 정답 수 | 13 / 11 / 14 | 15 / 15 / 18 |
| 다수결 정답률 | 12/30 (40.00%) | 16/30 (53.33%) |
| 다수결 비치명적 오답 | 18 | 14 |
| 회차별 판정에서 치명적 오답 | 2/90 | 0/90 |
| 세 회차 판정이 모두 일치한 문항 | 24/30 | 26/30 |
| Recall@5 (28문항) | 74.29점 | 74.29점 |
| Context Recall (28문항) | 74.29점 | 79.64점 |
| 근거 품질 | 86.72점 (10문항) | 87.05점 (14문항) |
| 2차 종합 점수 | 80.50점 | 83.34점 |

실험 4에서 [요청별로 연결 전후를 비교](evaluation.md#참조-조항-연결-측정)하면 필수 근거를 더 찾은 문항과 다수결 정답으로 바뀐 문항이 정확히 일치한다. 네 문항 모두 두 실험의 최초 5개 청크와 순서가 세 회차 내내 같았고, 연결 후 답변 12개 모두 새로 확보한 조항을 인용했다.

| 문항 | 추가로 인용한 근거 | Recall@5 → Context Recall | 정답 횟수 변화 |
|---|---|---:|---:|
| Q19 | 연구개발비 사용 기준 제83조제3항의 회수 금액 반납 기한 | 75 → 100 | 0/3 → 2/3 |
| Q21 | 혁신법 제13조제3항의 직접비·간접비 구분 | 50 → 100 | 0/3 → 3/3 |
| Q25 | 혁신법 제40조가 참조한 제39조의 적용 대상 | 50 → 100 | 0/3 → 3/3 |
| Q30 | 혁신법 제15조제1항제3호의 특별평가 사유 | 50 → 75 | 0/3 → 3/3 |

### 비용과 해석의 한계

- **입력량이 늘었다.** 90회 중 63회에 총 108개 청크를 추가했다. 평균 전달량은 5개에서 6.2개로, 생성 입력은 약 1,790토큰에서 2,042토큰으로 14% 늘었다. 토큰 수는 사용량이 기록된 83회와 86회의 평균이다. 시간 초과는 7회에서 4회로 줄었지만 Q29는 두 실험 모두 세 번씩 생성 중 시간 초과가 발생했다.
- **추가 근거만으로 해결되지 않은 문제가 있다.** 과잉 거절로 분류된 응답은 7회에서 10회로 늘었다. 최초 5개에 필요한 조항으로 이어지는 참조가 없거나, 참조가 모호하거나, 추가 한도를 넘으면 근거를 놓칠 수 있다. 근거 품질은 정답 중 필수 근거가 있는 문항만 평가해 두 실험의 대상이 다르다.
- **30문항의 반복 평가에는 불확실성이 남는다.** 두 실험의 최초 5개가 일치한 요청은 90쌍 중 87쌍이었다. 실험 4에서도 Q12·Q19·Q24·Q27은 회차별 판정이 갈렸다. Q19의 반납 기산점과 Q30의 잔액 처리 예외는 첫 회차 채점 모델 사이에서도 이견이 있었다. 특히 Q30은 등록 근거 하나를 놓치고도 정답을 받았다. 최종 보고 전 두 사례를 검토한다. 이번 결과만으로 치명적 오답 위험이 사라졌다고 볼 수 없다.

로컬의 `results/reference_linking/aggregate.json`에서 `summary.metrics`와 `diagnostics.reference_linking`, `diagnostics.context_usage`를 확인할 수 있다. 실험 3은 저장된 세 회차를 같은 집계 코드로 다시 계산했다.

### 다음 실험 후보 — 벡터 검색과 키워드 검색 결합

실험 4의 오답 14문항을 최종 입력에 포함된 필수 근거에 따라 나눴다. 근거 누락과 생성 오류가 함께 발생할 수 있어 이 분류만으로 오답 원인을 확정할 수 없다.

| Context Recall | 문항 | 관찰한 문제 |
|---|---|---|
| 0점 | Q02·Q11·Q14 | 참조를 추가해도 등록된 근거를 하나도 확보하지 못했다. |
| 0점 초과 100점 미만 | Q06·Q15·Q22·Q23·Q29 | 일부 근거를 놓쳤다. Q29는 시간 초과도 별도로 점검해야 한다. |
| 100점 | Q03·Q09·Q12·Q13·Q18·Q24 | 필수 사실이나 절차 순서, 비교 내용, 추가 정보 요청 등이 답변에서 빠졌다. |

검색 단계만 예비 점검했다. `deduplicated_ws`의 595개 청크 본문과 질문을 소문자로 바꾸고, 각 단어(`\w+`) 안에서 연속된 두 글자를 토큰으로 사용했다. BM25는 `k1=1.5`, `b=0.75`로 계산하고 질문의 중복 토큰은 한 번만 반영했다. 동점은 인덱스 순서를 따랐다.

필수 근거가 있는 28문항에서 BM25 단독 Recall@5는 **87.20점**이었다. 벡터 검색(74.29점)이 놓친 Q02·Q11·Q14에서 각각 50점, 100점, 75점을 얻었지만 Q13과 Q28은 100점에서 각각 75점과 66.67점으로 떨어졌다. 같은 참조 연결을 적용한 BM25의 Context Recall은 88.99점이었다. 이 점수는 같은 골든 셋에서 탐색한 결과로, 답변 생성과 채점은 수행하지 않았다.

## Part C 실험 5 — BM25 단독 검색

실험 4의 벡터 검색을 [BM25](../app/bm25.py)로 바꾼다. 위 예비 실험과 동일한 토큰화와 가중치를 사용한다. 최초 5개가 직접 참조한 조항을 최대 3개까지 추가하고, 10초 제한은 유지한다. 치명적 오답 수와 정답 수를 우선 비교한다.

첫 실행 `bm25`는 Q30의 Sonnet 교차 검증에서 출력이 세 번 잘려 중단됐다. [출력 한도와 Helium 추론 강도](llm_judge.md#스트리밍과-출력-한도)를 변경한 후에는 기존 기록을 보존하고 `bm25_8k`로 새로 시작한다. 검색 방식의 효과를 분리해 비교하려면 실험 4도 새 설정으로 실행한다.

`data/index/deduplicated_ws/metadata.json`이 있으면 기존 청크를 그대로 사용한다. BM25는 시작할 때 청크별 토큰 가중치를 메모리에 한 번 계산한다. 문서 벡터 파일과 임베딩 API 설정은 필요 없다. 일치하는 토큰이 있는 청크가 5개보다 적으면 그만큼만 고른다. 한 글자짜리 단어만 있는 질문은 검색 토큰이 없어 고정 거절문을 반환한다. 검색 점수가 0인 청크도 명시적인 참조 대상이면 추가할 수 있다.

```powershell
# 검색 결과만 확인 (API 호출 없음)
python -m app.retriever "외부 전문기술 활용비의 사용 한도는?" --retriever bm25 --index-dir data/index/deduplicated_ws --link-references

# 독립 실행 3회 및 자동 집계 (답변 생성과 채점 API 비용 발생)
python -m evaluation.pipeline --run bm25_8k --retriever bm25 --index-dir data/index/deduplicated_ws --link-references --repeat 3

# 같은 설정의 벡터 검색 대조군 (별도 유료 실행)
python -m evaluation.pipeline --run reference_linking_8k --retriever vector --index-dir data/index/deduplicated_ws --link-references --repeat 3
```

실행 계획만 확인하려면 평가 명령에 `--dry-run`을 추가한다. 새 설정의 실험이 중단되면 같은 명령에 `--resume`을 추가해 재개한다. BM25 종합 결과는 `results/bm25_8k/aggregate.json`에 저장한다. 단건 답변은 `python -m app.rag "질문" --retriever bm25 --index-dir data/index/deduplicated_ws --link-references --trace`로 확인할 수 있다. 서버에서는 실험 4의 환경 변수에 `$env:RAG_RETRIEVER = "bm25"`를 추가한다. 검색 방식을 생략하면 하이브리드 검색을 사용한다.

## Part C 실험 6 — 하이브리드 검색과 참조 연결

같은 계층형 청크 전체에서 벡터와 BM25 검색을 각각 수행한다. [RRF 구현](../app/hybrid.py)은 `chunk_id`로 두 순위를 연결한다. 순위는 1부터 시작하며 두 검색에 같은 가중치를 적용한다.

```text
RRF 점수 = 1 / (60 + 벡터 순위) + 1 / (60 + BM25 순위)
```

BM25 점수가 0이면 두 번째 항을 제외한다. 따라서 일치하는 검색어가 전혀 없으면 벡터 순위가 유지된다. 동점은 인덱스에 저장된 순서를 따른다. 상수 60은 이번 비교에서 고정한 초기값이다. RRF는 검색기별 원점수의 차이를 반영하지 않으며, 두 검색기에 모두 등장한 청크가 우선될 수 있다.

통합 순위 상위 5개를 먼저 고르고, 이들이 직접 참조하는 청크를 최대 3개 추가한다. Recall@5는 합친 순위의 상위 5개, Context Recall은 참조를 포함한 최종 입력을 대상으로 한다.

다섯 방식 일괄 실행에 `hybrid_refs`가 포함된다. 개별 실행 시에는 기존 계층형 인덱스와 임베딩 API 설정을 사용한다.

```powershell
# 개별 실험 계획 확인
python -m evaluation.pipeline --run hybrid_only --retriever hybrid --index-dir data/index/deduplicated_ws --link-references --repeat 3 --dry-run
```

하이브리드와 참조 연결은 기본으로 활성화된다. 이전 실험에서 설정한 서버 환경 변수는 기본값으로 복원한 뒤 서버를 재시작한다.

## 필수 근거를 직접 제공하는 Oracle Context 실험

검색을 생략하고 골든 셋에 등록된 PDF 원문만 생성기에 전달한다. 인덱스와 임베딩 설정은 필요 없다. [실험 설계와 리포트 읽는 법](oracle_context.md)을 참고한다.

```powershell
# 원문과 문항별 조각 수 확인 (API 호출 없음)
python -m evaluation.pipeline --oracle --dry-run

# 새 실험으로 전체 생성 및 채점 (유료 API 호출)
python -m evaluation.pipeline --oracle
```

중단했다면 `python -m evaluation.pipeline --oracle --resume`으로 이어서 실행한다. 결과는 `results/oracle_context/report.json`에 저장한다.

</details>

## 골든 셋 답변 수집

저장소 루트에서 가상환경을 활성화하고 `pip install -r requirements.txt`로 의존성을 설치한다. `.env`에 `API_KEY`, `EMBEDDING_BASE_URL`, `LLM_BASE_URL`, `LLM_MODEL`을 설정한다. `EMBEDDING_MODEL`의 기본값은 `text-embedding-3-small`이다. 인덱스가 없으면 먼저 `python -m app.ingest`를 실행한다. 색인 생성과 답변 수집은 외부 API 비용이 발생할 수 있다.

```powershell
# 새 실험에서 첫 문항만 실행
python -m evaluation.runner --run baseline --limit 1

# 나머지 문항을 이어서 실행
python -m evaluation.runner --run baseline --resume
```

처음부터 30문항을 모두 실행하려면 새 실험명으로 `python -m evaluation.runner --run experiment_01`을 실행한다. 서버를 따로 띄울 필요는 없다. [실행기](../evaluation/runner.py)는 `results/<실험명>/`에 실행 설정과 문항별 응답 기록을 저장한다. 이 단계에서는 답변을 수집하며 채점과 점수 집계는 후속 단계다.

## 1단계 검색 근거 충실성 평가

[채점 클라이언트](../evaluation/client.py)는 임베딩과 답변 생성에 쓰는 엘리스 `API_KEY`를 그대로 사용한다. 아래 설정에서 각 채점 모델의 OpenAI 호환 기본 주소와 모델명을 지정한다.

```dotenv
JUDGE_BASE_URL=https://mlapi.run/<Terra 엔드포인트 ID>/v1
JUDGE_MODEL=gpt-6.1-terra
JUDGE_CROSS_CHECK=majority
SONNET_BASE_URL=https://mlapi.run/<Sonnet 엔드포인트 ID>/v1
SONNET_MODEL=claude-sonnet-5-6
HELIUM_BASE_URL=https://mlapi.run/<Helium 엔드포인트 ID>/v1
HELIUM_MODEL=gemini-helium
```

기본값인 `majority`에서는 Terra가 치명적 오답을 판정한 단계에만 Sonnet을 호출한다. 두 판정이 다르면 Helium을 호출한다. Terra 단독 실험은 `JUDGE_CROSS_CHECK=off`로 실행할 수 있다. 설정을 바꾸면 새 실험명을 사용한다.

`report.json`의 `cross_checks`에서 문항별 투표와 채택된 판정을 확인한다. 교차 검증 요청의 사용량은 `api_usage.by_stage`에서 `sonnet.`과 `helium.`으로 시작하는 항목을 확인한다.

먼저 `evaluation.runner`로 답변을 수집한다. [채점 실행기](../evaluation/judge.py)는 같은 실험의 `responses.jsonl`에 저장된 문항만 사용한다. `--dry-run`은 API 호출이나 파일 변경 없이 [채점 지침](../evaluation/prompts/faithfulness.txt)과 함께 보낼 질문, 청크, 최종 답변을 화면에 표시한다.

```powershell
# 첫 문항의 채점 입력만 확인
python -m evaluation.judge --run baseline --stage faithfulness --limit 1 --dry-run

# 첫 문항 채점 (채점 모델 호출 비용 발생 가능)
python -m evaluation.judge --run baseline --stage faithfulness --limit 1

# 아직 채점하지 못한 문항부터 이어서 실행
python -m evaluation.judge --run baseline --stage faithfulness --resume
```

`--ids Q05 Q15 Q30`으로 문항을 선택할 수 있다. `--limit`을 함께 쓰면 선택한 문항 중 골든 셋 순서로 최대 N건을 처리한다. 이미 충실성 채점 기록이 있으면 `--resume`을 사용한다. 같은 실험에서 답변 수집과 채점은 순서대로 실행한다.

판정은 `results/<실험명>/evaluations.jsonl`에 문항당 한 줄로 저장한다. 근거 없는 주장이 있으면 치명적 오답, 답변 생성 시간 초과는 비치명적 오답이다. 충실성을 통과하면 2단계에서 정오를 판정한다.

## 2단계 정답 조건 평가

같은 실험의 1단계 결과 중 충실성을 통과한 문항만 대상으로 한다. [채점 지침](../evaluation/prompts/correctness.txt)에서 문항별로 필요한 부분을 골라 실제 전달 청크, 골든 셋 원문과 정답 조건을 함께 제공한다. `--dry-run`은 API를 호출하거나 파일을 변경하지 않는다.

```powershell
# 첫 대상 문항의 실제 지침과 채점 입력 확인
python -m evaluation.judge --run baseline --stage correctness --limit 1 --dry-run

# 첫 대상 문항만 채점 (채점 모델 호출 비용 발생 가능)
python -m evaluation.judge --run baseline --stage correctness --limit 1

# 나머지 대상 문항과 2단계 채점 실패 문항만 실행
python -m evaluation.judge --run baseline --stage correctness --resume
```

첫 실행 때는 `--resume` 없이 1단계 기록에 `correctness`를 추가한다. `--ids`와 `--limit`도 지원한다. 1단계를 실행하지 않은 문항과 통과하지 못한 문항은 자동으로 건너뛴다. 2단계가 완료되면 `verdict`에서 정답, 치명적 오답, 비치명적 오답을 구분할 수 있다. 채점 실패와 검수 대기는 판정을 보류한다.

## 근거 품질과 검색 지표 계산

답변 수집 때 사용한 PDF를 `data/raw/`에 둔다. [지표 계산 모듈](../evaluation/metrics.py)은 원문을 다시 전처리한 뒤 저장된 검색 청크와 최종 인용을 [골든 셋의 원문 위치](golden_set.md#원문-위치와-여러-페이지에-걸친-근거)에 대조한다. 임베딩과 LLM API를 호출하지 않는다.

```powershell
# 첫 문항의 계산 결과만 확인
python -m evaluation.judge --run baseline --stage metrics --limit 1 --dry-run

# 정오 판정 후 두 지표를 문항별로 저장
python -m evaluation.judge --run baseline --stage metrics

# 새로 수집했거나 판정이 확정된 문항을 이어서 계산
python -m evaluation.judge --run baseline --stage metrics --resume
```

답변 수집 직후에도 Recall@5와 Context Recall을 계산할 수 있다. 이때 정오가 미확정인 문항의 근거 품질은 `pending`으로 두고, 정오 판정 후 위의 `--resume` 명령으로 채운다.

| `evaluations.jsonl`의 필드 | 평가 대상과 기록 내용 |
|---|---|
| `metrics.recall_at_5` | 필수 근거가 있는 문항의 상위 5개 청크에서 온전히 찾은 근거 ID와 점수. 검색 전 시간 초과는 0점이며 검색을 마쳤다면 확보한 청크로 계산한다. |
| `metrics.context_recall` | 최종 생성 입력에서 온전히 찾은 근거 ID와 점수. 추가한 참조 청크까지 포함한다. |
| `metrics.evidence_quality` | 필수 근거가 있는 정답의 최종 인용에서 중복을 제거한 글자 수, 필수 근거와 겹친 글자 수, 온전히 인용한 근거 ID, 정밀도, 인용률과 점수. 인용이 없으면 0점이다. |

각 지표의 `score`는 100점 만점이다. 평가 제외(`skipped`)와 판정 대기(`pending`)는 `null`로 구분한다. [계산식과 예시](evaluation.md#4-근거-품질)를 참고한다.

## 실험 리포트 생성

충실성과 정답 조건 채점, 지표 계산을 마치면 [리포트 모듈](../evaluation/report.py)로 결과를 집계한다. 저장된 실행 설정과 응답, 판정, 골든 셋을 사용하며 API 호출은 없다.

```powershell
# 저장 없이 전체 JSON 미리 보기
python -m evaluation.report --run baseline --dry-run

# results/baseline/report.json 생성 또는 갱신
python -m evaluation.report --run baseline
```

`summary`에서 판정별 문항 수, 지표별 평균과 대상 수, 2차 종합 점수를 확인한다. `by_question_type`과 `by_difficulty`는 유형과 난이도별 성적을, `diagnostics`는 원인별 문항 ID와 환각률, 과잉 거절률을 보여준다. `timings_ms`와 `api_usage`에는 단계별 소요 시간과 토큰 사용량이 있다.

미완료 문항이 있으면 중간 리포트를 저장하고 종료 코드 1을 반환한다. `incomplete`에서 문항별로 남은 작업을 확인하고 해당 단계 실행 후 리포트를 다시 생성한다. 이때까지 `summary.secondary_score`와 `ranking_key`는 `null`이다. [집계 규칙](evaluation.md#실험-리포트)을 참고한다.

## 평가 모델 신뢰성 검증

[검증 도구](../evaluation/reliability.py)는 최초 1차 채점이 끝난 실험의 질문·생성 입력·답변을 고정한다. 임베딩과 답변 생성을 다시 실행하지 않는다. 근거 제거 미리 보기는 저장된 `baseline_v2`를 사용한다. 이전 판정 일관성 실험은 현재 채점 프롬프트가 달라 저장된 리포트로 확인한다. 실제 검증 실행 예시의 `baseline`은 위에서 새로 평가한 실험이다. 실행 전에 실험명과 근거 제거 계획을 해당 기록에 맞춘다.

### 1. 판정 일관성

```powershell
# 최초 채점과 입력이 같은지 검사하고 추가 채점 건수만 확인
python -m evaluation.reliability consistency --run baseline --dry-run

# 2회차와 3회차를 순차 실행 (채점 API 비용 발생)
python -m evaluation.reliability consistency --run baseline
```

기존 1회차에 이어 충실성과 정답 조건을 두 번 더 채점한다. 충실성 실패는 치명적 오답으로 확정하고 해당 회차의 정답 조건은 생략한다. 시간 초과 문항은 세 회차 모두 비치명적 오답으로 처리한다. `baseline_v2`에서는 시간 초과 2건을 제외한 28문항을 두 번씩 처리한다. 재시도를 제외하면 최대 112회 호출한다.

세 번의 최종 판정이 모두 같은 문항의 비율을 전체와 시간 초과 제외로 나눠 보고한다. 이 실험은 평가 모델별로 한 번만 수행한다.

### 2. 충실성 프롬프트 검증

```powershell
# 질문, 답변과 실제 전달 청크를 출력한다. [[ ]]로 표시된 원문이 제거 대상이다.
python -m evaluation.reliability ablation --run baseline_v2 --golden-set data/evaluation/golden_set_v2.json --preview

# 새 실험의 실제 답변에 맞춰 계획을 조정한 뒤 제거 범위 확인
python -m evaluation.reliability ablation --run baseline --preview

# 새 실험의 5문항을 검토한 뒤 충실성만 다시 채점 (채점 API 비용 발생)
python -m evaluation.reliability ablation --run baseline
```

[기본 계획](../data/evaluation/ablation_plan.json)은 Q01, Q02, Q09, Q10, Q20을 후보로 제시한다. 작성자가 최초 판정과 무관하게 원래 청크가 답변의 모든 사실을 뒷받침하는지, 표시된 부분을 빼면 핵심 주장의 근거가 다른 곳에도 남지 않는지 확인한다. 다른 계획은 `--plan 경로.json`으로 지정할 수 있다.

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
