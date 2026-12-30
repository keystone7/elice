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

## 자동 채점 준비

[채점 클라이언트](evaluation/client.py)는 생성 모델의 `LLM_BASE_URL`, `LLM_MODEL`과 별개로 다음 변수를 읽는다. `JUDGE_BASE_URL`은 해당 모델의 OpenAI 호환 기본 주소로 설정한다. 별도 키가 필요할 때만 `JUDGE_API_KEY`를 지정하고, 생략하면 기존 `API_KEY`를 사용한다.

```dotenv
JUDGE_BASE_URL=https://mlapi.run/<Terra 엔드포인트 ID>/v1
JUDGE_MODEL=gpt-6.1-terra
```

현재는 단일 채점 호출과 [결과 검증](evaluation/schemas.py)까지 구현했다. 문항별 프롬프트 구성, 단계 간 실행 제어와 채점 결과 파일 저장은 후속 단계다.

## 테스트

외부 API를 호출하지 않고 실행기와 채점 클라이언트, 데이터 검증 테스트를 실행할 수 있다.

```powershell
python -m unittest discover -s tests -v
```
