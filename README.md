# Get(it)Done · Research Agent

[![tests](https://github.com/JinHeeWond/agent/actions/workflows/tests.yml/badge.svg)](https://github.com/JinHeeWond/agent/actions/workflows/tests.yml)

> **문제** 검색이 필요한 복합 질문에 LLM 한 번 호출로는 근거 없는 답이 나오고, 단순 에이전트 루프는 질문 반복·무한 재작업에 빠진다.<br>
> **설계** LangGraph로 **Central Router** 에이전트를 직접 설계했다. 모든 노드가 router로 돌아오고, router가 명확화 질문 → 계획 → 한/영 병렬 검색 → 초안 → 자기 비평(reflection) 순서와 루프 상한을 한곳에서 통제한다.<br>
> **결과** Get(it)Done(2025 SW창업경진대회 우수상, 2026-1 캡스톤 최우수) 에이전트 설계의 바탕이 되었다. 회고하며 재작업 루프·멀티턴 버그 2건을 찾아 고쳤고, API 없이 돌아가는 테스트 21개와 리플렉션 전후 품질 평가 스크립트를 붙였다.

`LangGraph` `LangChain` `Gemini` `Tavily Search` `Python` `pytest`

<!-- 데모 GIF: `vhs demo/demo.tape`로 docs/demo.gif를 만든 뒤 아래 주석을 해제
<p align="center"><img src="docs/demo.gif" alt="demo: clarify → plan → search → draft → reflect" width="760"></p>
-->

<p align="center">
  <img src="docs/workflow_graph.png" alt="Central Router Agent workflow graph" width="560">
</p>

터미널 진행 표시 (형식 예시):

```text
User: EV market in South Korea vs Japan in 2025, for an investor memo
  [router]     request is specific -> thinking step
  [planner]    N-step research plan
  [researcher] N unique sources after dedup
  [generator]  draft written
  [router]     reflection: major gaps found -> re-plan
  [planner] → [researcher] → [generator]
  [router]     reflection: draft accepted -> done
```

---

## 1. 아키텍처: Central Router

노드끼리 직접 연결하지 않고 모두 **router**를 거치게 했다. 분기 조건이 한 파일(`router.py`)에 모이고, 루프 횟수 제어와 테스트가 쉬워진다.

| 노드 | 역할 |
|:---|:---|
| **router** | PM 역할. 마지막 메시지와 `response_type`으로 다음 노드 결정. 리플렉션, 러닝 서머리, 루프 안전망 포함 |
| **qa** | 요청이 모호하면 객관식 명확화 질문을 만들고 사용자 답을 기다림 |
| **planner** | 요청을 최대 10단계 JSON 리서치 플랜으로 분해 |
| **researcher** | 단계마다 LLM이 한/영 검색어를 만들어 Tavily 검색 → URL·제목 유사도로 병합·중복 제거 |
| **generator** | 검색 결과만 근거로 출처 URL을 단 초안 작성 |

```
__start__ → router ─┬→ qa → __end__
                    ├→ planner ───┐
                    ├→ researcher ┼→ router (보고)
                    ├→ generator ─┘
                    ├→ router (self-loop: "생각" 단계)
                    └→ __end__
```

## 2. 설계하며 해결한 문제

| 문제 | 해결 |
|:---|:---|
| 명확화 질문을 계속 반복함 | 질문 횟수 상한(2회) + 이전 질문과 해시·`difflib` 유사도 0.9 이상이면 스킵 |
| 리플렉션이 사소한 지적에도 재작업 → 무한 루프 | 비평을 다시 True/False로 판정, 상한 2회 도달 시 초안 + 비평을 묶어 종료 |
| 대화가 길어지면 프롬프트가 터짐 | 최근 대화 8,000토큰 윈도잉, 12,000토큰을 넘으면 오래된 구간을 600토큰 요약으로 `memory_summary`에 축약 |
| 검색 결과 중복 | URL 중복 + 제목 유사도 0.9 이상 중복 제거 후 Tavily score 상위 8개만 사용 |
| 한/영 혼용 검색 품질 | `RESEARCH_LANG_MODE`(en / ko / both)와 `OUTPUT_LANG` 분리 |
| reflect ↔ router 왕복이 복잡함 | reflect 노드의 판단을 router로 흡수해 그래프 단순화 |

### 회고하며 찾은 버그 (2026-12 리팩터링)

가짜 LLM으로 그래프 전체를 돌리는 테스트를 붙이다가, 노트북 단계에서 보이지 않던 버그 두 개를 찾았다. 둘 다 `tests/test_router.py`에 회귀 테스트로 남겼다.

| 버그 | 원인 | 수정 |
|:---|:---|:---|
| 리플렉션이 "다시 하라"고 판단하면 재검색·재작성 없이 **플랜 JSON이 최종 보고서로 출력** | 초안이 끝난 뒤에도 `response_type`이 남아, 재계획 직후 router가 곧바로 리플렉션을 다시 돌림 | 리플렉션은 "방금 generator가 초안을 낸 경우"에만 수행하고, 재계획·종료 시 상태 초기화 |
| 같은 세션의 **두 번째 질문부터 검색 없이 질문 자체를 보고서로 출력** | 위와 같은 원인 + 이전 질문의 리플렉션/명확화 횟수가 그대로 남음 | 보고서가 끝나면 턴 상태 초기화 |

같이 고친 것: "생각" 단계를 특정 문자열 대신 `response_type="thinking"` 상태값으로 판단, 선언만 돼 있던 `router_loop_count`로 턴당 router 호출 상한(20회) 구현, `"True."` 같은 판정 변형 파싱, ```` ```json ```` 펜스 제거 시 끝 글자가 잘리던 문제, 서비스 종료된 `gemini-1.5-flash`를 설정 가능한 `GEMINI_MODEL`(기본 `gemini-flash-latest`)로 교체.

## 3. 평가: 리플렉션이 실제로 품질을 올리는가

`eval/run_eval.py`가 15개 리서치 질문으로 **같은 실행 안의 첫 초안(리플렉션 전)과 최종 초안(리플렉션 후)**을 비교한다. 같은 질문·같은 검색 결과에서 출발하므로 차이는 리플렉션에서만 생긴다.

- 절대 평가: 관련성 / 완결성 / 근거성(출처 인용) / 구조, 각 1~5점 (LLM-as-judge, temperature 0)
- 쌍대 비교: 두 초안 중 더 나은 쪽 선택, A/B 순서를 무작위로 섞어 위치 편향 완화
- 비용: 재작업 비율, 리플렉션으로 늘어난 응답 시간

```bash
python -m eval.run_eval            # 결과: eval/results/summary.md
```

<!-- EVAL_RESULTS: eval/results/summary.md 내용을 여기에 붙여넣기 -->

## 4. 실행

```bash
pip install -r requirements.txt
cp .env.example .env               # GOOGLE_API_KEY, TAVILY_API_KEY 입력
python -m getitdone_agent          # 대화형 실행 (quit으로 종료)
python -m getitdone_agent --verbose        # 프롬프트·검색어까지 출력
python -m getitdone_agent --no-reflection  # 리플렉션 끄기

pip install -r requirements-dev.txt
pytest -q                          # API 키 없이 실행 (LLM·검색은 가짜로 대체)
```

## 5. 파일 구성

```
getitdone_agent/
  router.py     중앙 라우터: 분기, 리플렉션, 루프 상한
  nodes.py      qa / planner / researcher / generator
  tools.py      LLM·검색 호출 (프롬프트)
  utils.py      중복 제거, 윈도잉, 질문 중복 감지 등 순수 함수
  memory.py     러닝 서머리
  graph.py      그래프 조립 (build_graph)
  config.py     모델·예산·상한 설정 (.env로 덮어쓰기)
tests/          단위 테스트 + 가짜 LLM 통합 테스트
eval/           리플렉션 전후 품질 평가
demo/           데모 GIF 녹화 스크립트 (vhs)
notebooks/      개발 과정 노트북 (아래 순서)
legacy/         중간 단계 스크립트 원본
```

## 6. 개발 과정

Colab·Jupyter에서 단계별로 실험하며 만든 뒤, 실행 가능한 패키지로 정리했다. 노트북 하나가 설계 단계 하나에 대응한다.

| 순서 | 파일 | 내용 |
|:---:|:---|:---|
| 1 | `notebooks/ollama.ipynb` | 로컬 LLM(Ollama)으로 라우터 + 전문가 노드 뼈대 검증 |
| 2 | `notebooks/agent.ipynb` | Gemini로 전환. reflect를 별도 노드로 둔 첫 버전 |
| 3 | `notebooks/reflect.ipynb`, `legacy/reflect.py` | 리플렉션 루프 안정화, 도메인 화이트리스트 점수화, 검색 결과 병합 |
| 4 | `notebooks/reflectandagent.ipynb` | reflect를 router에 통합, "생각" self-loop, API 키 `.env` 분리 |
| 5 | `getitdone_agent/` | 모듈 분리, 버그 수정, 테스트·평가 추가 (현재 버전) |

`reflectandagent.py`는 예전 실행 방법 호환용으로 남겨 두었다 (`python -m getitdone_agent`와 같다).

## 7. 한계와 다음 단계

- 리플렉션 판정이 여전히 LLM의 True/False 한 단어에 의존한다. 이 경험이 Get(it)Done에서 정확도·일관성·맥락 유지 기준의 응답 품질 평가 프레임워크를 따로 만든 계기가 되었다.
- 재계획 시 planner는 원래 질문만 보고, 비평은 generator 프롬프트의 대화 기록으로만 반영된다. 비평을 planner에 직접 넘기는 것이 다음 개선 후보다.
- `InMemorySaver`라 프로세스가 끝나면 대화가 사라진다. 서비스에서는 영속 체크포인터를 쓴다.
- 초기 커밋에 API·SSH 키가 포함됐던 것을 발견해 히스토리를 재작성하고 모든 키를 폐기했다. 이후 `.env` + `.gitignore`로 관리한다.
