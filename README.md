# Get(it)Done · AI Agent 개발 과정

> Get(it)Done 캡스톤 프로젝트에서 제가 담당한 **AI Agent 아키텍처 설계 파트의 개발 기록**입니다.
> 서비스 전체(Next.js 프론트엔드, FastAPI 백엔드, 인증/DB)의 레포가 아니라,
> 그 안에 들어갈 에이전트 코어를 LangGraph로 설계하고 반복 개선한 과정을 담은 레포입니다.

`LangGraph` `LangChain` `Gemini 1.5 Flash` `Tavily Search` `Ollama` `Python`

<p align="center">
  <img src="workflow_graph.png" alt="Central Router Agent workflow graph" width="640">
</p>

---

## 1. 이 레포의 성격

- **Google Colab / Jupyter에서 실험하며 만든 코드**를 단계별로 올린 것이라 커밋 수는 적습니다. 대신 노트북 하나하나가 설계 단계 하나에 대응합니다.
- 목표는 "검색이 필요한 복합 질문을 받았을 때, 스스로 계획을 세우고 검색하고 초안을 쓰고 자기 비평까지 돌리는 에이전트"를 처음부터 끝까지 직접 구성해 보는 것이었습니다.
- 여기서 검증한 구조(중앙 라우터 + 전문가 노드 + 리플렉션 루프)가 Get(it)Done 서비스의 에이전트 설계와 응답 품질 평가 기준의 바탕이 되었습니다.

## 2. 아키텍처: Central Router 방식

모든 노드가 작업을 마치면 **router**에게 보고하고, router가 상태를 보고 다음 노드를 결정합니다.
노드끼리 직접 연결하지 않고 router를 거치게 해서, 분기 조건이 한 곳에 모이고 루프 횟수 제어가 쉬워집니다.

| 노드 | 역할 |
|:---|:---|
| **router** | PM 역할. 마지막 메시지 타입(Human / Tool / AI)과 `response_type`을 보고 다음 노드를 결정. 리플렉션 판단, 러닝 서머리 갱신, 안전망(기본 planner 라우팅) 포함 |
| **qa** | 요청이 모호하면 객관식 형태의 명확화 질문을 생성하고 사용자 답변을 기다림 (`END`로 종료) |
| **planner** | 요청을 최대 10단계의 JSON 리서치 플랜으로 분해 (`id / title / description / research / dependencies / complexity`) |
| **researcher** | 플랜의 각 단계에 대해 LLM이 검색어를 생성하고 Tavily로 웹 검색. 결과를 병합·중복 제거 |
| **generator** | 검색 결과를 근거로 보고서 초안 작성 |
| **reflect** | 초안을 비평하고 재작업 필요 여부를 True/False로 판단 (최종 버전에서는 router에 통합) |

```
__start__ → router ─┬→ qa → __end__
                    ├→ planner ───┐
                    ├→ researcher ┼→ router (보고)
                    ├→ generator ─┘
                    ├→ router (self-loop: "생각" 단계)
                    └→ __end__
```

### 상태 (AgentState)

```python
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    next_node: str            # router가 결정한 다음 노드
    response_type: str        # 마지막 응답의 종류 (search_summary / report_draft ...)
    memory_summary: str       # 오래된 대화를 요약한 러닝 서머리
    clarification_count: int  # 명확화 질문 횟수 (상한 2회)
    reflection_count: int     # 리플렉션 횟수 (상한 2회)
    router_loop_count: int
```

## 3. 설계 과정에서 해결한 문제들

| 문제 | 해결 |
|:---|:---|
| 명확화 질문을 계속 반복하며 끝나지 않음 | `clarification_count` 상한(2회) + 이전 질문과 유사도 0.9 이상이면 스킵하는 중복 질문 감지 (`difflib`) |
| 리플렉션이 사소한 지적에도 재작업을 돌려 무한 루프 | 비평 결과를 LLM이 다시 True/False로 판정하게 하고, `reflection_count` 2회 도달 시 현재 초안 + 비평을 묶어 강제 종료 |
| 대화가 길어지면 프롬프트가 터짐 | 최근 대화 8,000토큰 예산으로 윈도잉, 12,000토큰 초과 시 오래된 구간을 600토큰 요약으로 축약해 `memory_summary`에 보관 |
| 검색 결과 중복·저품질 | URL·제목 유사도 기반 병합/중복 제거. `reflect.py` 단계에서는 도메인 화이트리스트·블랙리스트 점수화도 실험했으나, 최종 버전에서는 Tavily score 정렬로 단순화 |
| 사용자가 "왜 플래너로 갔는지" 알 수 없음 | router가 바로 planner로 가지 않고 "요청이 명확하다"는 AI 메시지를 남긴 뒤 자기 자신으로 돌아오는 **self-loop "생각" 단계** 추가 |
| 노드가 많아질수록 reflect ↔ router 왕복이 복잡해짐 | reflect 노드의 판단 로직을 router로 흡수해 그래프를 단순화 (최종 버전) |
| 한/영 혼용 검색 품질 | `RESEARCH_LANG_MODE`(en / ko / both)와 `OUTPUT_LANG` 분리 설정 |

## 4. 파일 구성 (개발 순서)

| 순서 | 파일 | 내용 |
|:---:|:---|:---|
| 1 | `ollama.ipynb` | 로컬 LLM(Ollama)으로 돌린 초기 실험. 라우터 + 전문가 노드 뼈대 검증 |
| 2 | `agent.ipynb` | Gemini 1.5 Flash로 전환. reflect 노드를 별도 노드로 둔 첫 버전 |
| 3 | `reflect.ipynb` / `reflect.py` | 리플렉션 루프 안정화, 도메인 화이트리스트 점수화, 검색 결과 병합 로직 추가 |
| 4 | `reflectandagent.ipynb` / `reflectandagent.py` | **최종 버전.** reflect를 router에 통합, router self-loop "생각" 단계, API 키 `.env` 분리 |
| – | `workflow_graph.png` | 최종 그래프를 `app.get_graph().draw_png()`로 출력한 이미지 |

`reflectandagent.py`는 최종 노트북을 실행용 스크립트로 정리한 것이고, `reflect.py`는 중간 단계 노트북을 그대로 내보낸 것입니다. 실행은 `reflectandagent.py` 기준으로 보시면 됩니다.

## 5. 실행 방법

```bash
pip install -r requirements.txt
cp .env.example .env   # GOOGLE_API_KEY, TAVILY_API_KEY 입력
python reflectandagent.py
```

실행하면 터미널에서 대화형으로 동작합니다. 모호한 요청을 넣으면 객관식 명확화 질문이 먼저 나오고, 명확한 요청은 플랜 → 검색 → 초안 → 비평 순으로 진행됩니다. `quit`으로 종료합니다.

그래프 이미지 생성에는 `pydot`과 시스템 `graphviz`가 필요합니다. 없으면 그래프 저장만 건너뛰고 에이전트는 정상 동작합니다.

## 6. 한계와 배운 점

- 라우팅 판단 일부가 특정 문자열("Okay, your request is clear")에 의존합니다. 서비스 코드에서는 `response_type` 같은 명시적 상태 값으로 바꿔야 합니다.
- 리플렉션 판정을 LLM의 True/False 한 단어에 맡기고 있어, 평가 기준이 흔들릴 수 있습니다. 이 경험이 Get(it)Done에서 정확도·일관성·맥락 유지 기준의 응답 품질 평가 프레임워크를 따로 만들게 된 계기였습니다.
- `InMemorySaver` 체크포인터라 프로세스가 끝나면 대화가 사라집니다. 서비스에서는 영속 체크포인터로 교체했습니다.
- 초기 커밋에 API 키와 SSH 키가 포함되었던 이력이 있어 히스토리를 재작성하고 모든 키를 폐기했습니다. 이후 `.env` + `.gitignore`로 관리합니다.
