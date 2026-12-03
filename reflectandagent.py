#!/usr/bin/env python
# coding: utf-8
"""
Get(it)Done AI Agent - 최종 버전 (Central Router 방식)

router(PM)가 상태를 보고 qa / planner / researcher / generator 중 다음 노드를 결정하고,
초안이 나오면 router 안에서 자기 비평(reflection)을 수행해 재작업 여부를 판단한다.

실행:
    pip install -r requirements.txt
    cp .env.example .env   # GOOGLE_API_KEY, TAVILY_API_KEY 입력
    python reflectandagent.py
"""

import os
import re
import json
import hashlib
import difflib
from difflib import SequenceMatcher
from typing import TypedDict, Annotated, List, Dict, Any, Optional

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, END
from tavily import TavilyClient

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


# ==========================================================
# 1. AgentState 및 설정값
# ==========================================================
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    next_node: str
    response_type: str
    memory_summary: str
    clarification_count: int
    reflection_count: int
    router_loop_count: int


# === 컨텍스트 윈도우/서머리 예산 ===
CONTEXT_BUDGET_TOKENS = 8000       # 프롬프트에 실을 '최근 대화' 토큰 예산
SUMMARIZE_AT_TOKENS   = 12000      # 이 이상 커지면 오래된 구간을 요약해 memory_summary에 축약
SUMMARY_MAX_TOKENS    = 600        # 러닝 서머리 길이 목표(LLM에 요청)

# === 입출력 언어 설정 ===
RESEARCH_LANG_MODE = "both"  # "en" | "ko" | "both"
OUTPUT_LANG = "en"           # "en" | "ko"


def setup_environment():
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY가 설정되지 않았습니다. .env 또는 환경변수를 확인하세요.")
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY
    return TavilyClient(api_key=TAVILY_API_KEY)


tavily_client = setup_environment()

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY가 설정되지 않았습니다. .env 또는 환경변수를 확인하세요.")

model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY
)

json_model = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    model_kwargs={"response_mime_type": "application/json"},
    google_api_key=GOOGLE_API_KEY
)


# ==========================================================
# 2. 헬퍼 함수
# ==========================================================
def _norm_text(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, _norm_text(a), _norm_text(b)).ratio()


def merge_and_dedup_results(*lists):
    """
    여러 검색 결과 리스트를 합치고 URL/제목 유사도로 중복 제거한 뒤
    Tavily score 기준 상위 8개를 반환한다.
    (reflect.py 단계의 도메인 화이트리스트/블랙리스트 점수화는 최종 버전에서 제외)
    """
    merged = []
    seen_urls = set()

    # 1) URL 중복 제거
    for lst in lists:
        for r in lst or []:
            url = r.get("url") or ""
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            merged.append(r)

    # 2) 제목 유사도 기반 중복 제거
    deduped = []
    for r in merged:
        title = r.get("title") or ""
        is_dup = False
        for kept in deduped:
            if _similar(title, kept.get("title") or "") > 0.9:
                is_dup = True
                break
        if not is_dup:
            deduped.append(r)

    # 3) 점수 정렬
    deduped.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)

    # 4) 상위 N개만 반환 (너무 많으면 생성 품질 저하)
    return deduped[:8]


def _approx_tokens(text: str) -> int:
    # 대략 4문자 ≈ 1토큰 가정 (모델 무관 근사치)
    if not text:
        return 0
    return max(1, len(text) // 4)


def _build_serialized_history(messages: List[BaseMessage]) -> str:
    """모든 메시지를 직렬화 (요약 트리거 계산용)"""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage):
            if not getattr(m, "tool_calls", []):
                lines.append(f"Assistant: {m.content}")
    return "\n".join(lines)


def _get_conversation_history_windowed(state: AgentState, budget_tokens: int = CONTEXT_BUDGET_TOKENS) -> str:
    """
    memory_summary(러닝 서머리) + 최근 대화만 모아
    LLM에 넣을 컨텍스트 문자열을 만든다.
    """
    recent_blocks: List[str] = []
    used = 0
    # 최신부터 거꾸로 모으면서 예산 소진 시 중단
    for m in reversed(state["messages"]):
        # Human/AI만 최근 대화에 포함 (툴콜 내용은 제외)
        if isinstance(m, HumanMessage):
            s = f"User: {m.content}"
        elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", []):
            s = f"Assistant: {m.content}"
        else:
            continue
        t = _approx_tokens(s)
        if used + t > budget_tokens:
            break
        recent_blocks.append(s)
        used += t

    recent_part = "\n".join(reversed(recent_blocks)).strip()
    summary_part = (state.get("memory_summary") or "").strip()
    if summary_part and recent_part:
        return f"[SUMMARY]\n{summary_part}\n\n[RECENT]\n{recent_part}"
    elif summary_part:
        return f"[SUMMARY]\n{summary_part}"
    else:
        return recent_part


def _maybe_update_memory_summary(state: AgentState) -> Optional[str]:
    """
    대화가 SUMMARIZE_AT_TOKENS를 넘으면,
    '오래된 구간'을 요약해 memory_summary에 누적한다.
    반환값: 갱신된 summary 문자열(없으면 None)
    """
    full = _build_serialized_history(state["messages"])
    if _approx_tokens(full) < SUMMARIZE_AT_TOKENS:
        return None  # 아직 여유 있음

    # 앞쪽 60%를 요약 대상으로 잡는다
    midpoint = max(1, len(full) * 6 // 10)
    old_chunk = full[:midpoint]

    prompt = f"""
당신은 대화 러닝 서머리 요약기입니다.
아래 '오래된 대화'를 읽고, 앞으로의 작업에 필요한 핵심만 한국어로 간결하게 요약하세요.
- 사용자 선호/제약(예산, 일정, 선호 스타일)
- 이미 내려진 결정/합의
- 해결된/미해결 이슈, 액션아이템
- 불필요한 잡담/중복 제거
- {SUMMARY_MAX_TOKENS} 토큰 이내 목표

[오래된 대화]
{old_chunk}
"""
    try:
        summary = model.invoke(prompt).content.strip()
    except Exception:
        summary = ""

    # 이전 요약과 합치기
    prev = (state.get("memory_summary") or "").strip()
    new_summary = (prev + "\n" + summary).strip() if summary else prev or ""

    # 최근 구간은 messages에 그대로 남아 있고, 프롬프트 구성은 windowed 함수가 담당한다.
    return new_summary or None


def _get_last_user_message(state: AgentState) -> str:
    """가장 최근 Human 메시지의 content만 반환 (토픽 섞임 방지용)"""
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def _strip_json_fence(content: str) -> str:
    """모델이 ```json 마크다운으로 감싸 응답한 경우 래퍼를 제거한다."""
    content = content.strip()
    if content.startswith("```json"):
        content = content.strip("```json").strip("```").strip()
    return content


def is_ambiguous_with_llm(query: str) -> bool:
    """Judges whether the user's request is ambiguous using an LLM."""
    print(f"\n[LLM Check] Is the conversation ambiguous?\n--- Conversation ---\n{query}\n--------------------")
    system_prompt = """
    You are an expert at judging the ambiguity of user requests.
    Based on the entire conversation history, you must determine if the information is specific enough to carry out the user's final goal.

    <Criteria>
    - A user's first question is ambiguous if it is too broad, lacking a subject, target, or purpose (e.g., "Write a report").
    - Even if the user has provided an answer, the request is still ambiguous if key information required to start the task is still missing.
    - If the conversation has progressed enough that a concrete plan can be created, it is no longer ambiguous.

    <Examples>
    - Conversation: "User: Write a report" -> Ambiguous (What is the topic?)
    - Conversation: "User: Write a report\nAssistant: What is the topic?\nUser: A marketing analysis report" -> Still ambiguous (What product? For whom?)
    - Conversation: "User: Write a marketing analysis report on the new robot vacuum sold on Coupang for the executive team." -> Specific (not ambiguous)

    Analyze the user's request and respond ONLY in the following JSON format.
    {"is_ambiguous": boolean, "reason": "The reason for your judgment."}
    """
    try:
        response = json_model.invoke(system_prompt + f"\n\nConversation History:\n\"{query}\"")
        result = json.loads(_strip_json_fence(response.content))
        is_ambiguous = result.get("is_ambiguous", True)
        reason = result.get("reason", "No reason provided.")
        print(f"Decision: Ambiguous = {is_ambiguous} (Reason: {reason})")
        return is_ambiguous
    except Exception as e:
        print(f"Error during ambiguity check: {e}")
        return True  # 오류 시 안전하게 QA 노드로 보냄


def _generate_search_query_with_llm(plan_description: str, conversation_history: str, lang: str = "en") -> str:
    """
    Generate a short, search-ready query in the requested language.
    lang: "en" | "ko"
    """
    print(f"\n[LLM Check] Optimizing search query ({lang}): '{plan_description}'")
    lang_clause = "in English" if lang == "en" else "in Korean"
    system_prompt = f"""
You convert a research step and chat history into a concise, high-intent search query {lang_clause}.
- Keep it SHORT (3~8 words).
- Include destination or key nouns if implied.
- Remove filler words.
- No quotes or extra commentary.
Return ONLY the query text.
"""
    response = model.invoke(system_prompt + f"\n\nPlan/Step: \"{plan_description}\"\nConversation: \"{conversation_history}\"")
    optimized_query = (response.content or "").strip()
    print(f"Decision: Optimized query ({lang}) = '{optimized_query}'")
    return optimized_query


# ==========================================================
# 3. Tool 정의
# ==========================================================
def generate_clarifying_question_tool(query: str) -> List[dict]:
    """Generates clarifying questions and options when the user's request is ambiguous."""
    print(f"\n[Tool Call] generate_clarifying_question_tool: '{query}'")
    system_prompt = """
    You are a proactive assistant that helps users accomplish their goals by gathering essential information.
    Your task is to identify key missing pieces of information in the user's request and ask concise, clear questions to get that information.
    The response must be in a specific JSON format. Do not add any extra text or explanations.

    <Criteria for a Good Clarifying Question>
    - The question should be specific, not general.
    - Provide at least 3 multiple-choice options for the user to select from.
    - Ask all questions in **English**.

    <Output Format>
    Return a JSON array of objects. Each object represents a question.
    [
      {"question": "What is the primary topic of your request?", "choices": ["Report on technology trends", "Analysis of market share", "Comparison of two products"]},
      {"question": "Who is the intended audience?", "choices": ["Executives", "Engineers", "General public"]},
      ...
    ]
    <Critical Requirements>
    - NO extra metadata, explanations, or wrapper objects.
    - Return pure JSON only.
    """
    user_prompt = f'userInput: "{query}"'
    try:
        response = json_model.invoke(system_prompt + "\n\n" + user_prompt)
        return json.loads(_strip_json_fence(response.content))
    except json.JSONDecodeError as e:
        print(f"[Warn] JSON parsing failed: {e}")
        return [{"question": "What additional information can you provide to clarify your request?", "choices": ["Purpose", "Target audience", "Budget", "Duration"]}]
    except Exception as e:
        print(f"[Warn] Unexpected error occurred: {e}")
        return [{"question": f"An error occurred while processing your request. (Error: {e})", "choices": ["Yes", "No"]}]


def create_plan_tool(query: str) -> Optional[List[Dict[str, Any]]]:
    """명확해진 사용자 요청을 바탕으로, 구조화된 리서치 계획을 JSON 객체 배열로 생성합니다."""
    print(f"\n[Tool Call] create_plan_tool: '{query}'")
    system_prompt = """
You are a planner that must always return a valid JSON array where each step is a separate object.
<planning_rules>
1. Break down the user request into clear, actionable steps for research.
2. Each step MUST be its own object in an array.
3. MAXIMUM 10 steps allowed - create high-level phases for complex tasks.
4. Steps should be logically ordered and atomic (one clear action per step).
5. Number steps sequentially starting from 1.
6. Set dependencies only when a step genuinely cannot start without another step completing.
</planning_rules>
<output_format>
Return ONLY a JSON array of step objects:
[
  {
    "id": 1,
    "title": "Clear, actionable step title",
    "description": "Detailed explanation of what needs to be done in this step",
    "status": "pending",
    "research": true,
    "dependencies": [],
    "complexity": 3
  }
]
</output_format>
<critical_requirements>
- NO extra metadata, explanations, or wrapper objects.
- Return pure JSON only.
</critical_requirements>
"""
    response = json_model.invoke(system_prompt + f"\n\nUser Request: \"{query}\"")
    try:
        return json.loads(_strip_json_fence(response.content))
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[Warn] create_plan_tool failed to return valid JSON: {e}")
        return None


def web_search_tool(query: str) -> List[Dict[str, Any]]:
    print(f"\n[Tool Call] web_search_tool: '{query}'")
    try:
        search_results = tavily_client.search(query, search_depth="advanced", max_results=3)
        return search_results.get("results", []) or []
    except Exception as e:
        print(f"[Warn] Tavily error: {e}")
        return []


def reflect_and_critique_tool(conversation: str) -> str:
    print("\n[Tool Call] reflect_and_critique_tool")
    system_prompt = """
    You are an expert critic and strategist. Your task is to review the final draft of a report or plan and provide a constructive critique and recommendations for improvement.

    <Instructions>
    - Analyze the content for clarity, completeness, logical flow, and alignment with the original user request.
    - Identify strengths and weaknesses of the draft.
    - Provide specific, actionable suggestions for improvement.
    - Write the entire critique in **English**.
    - Do not rewrite the draft itself, only provide the critique.

    Return only the critique and suggestions in a well-structured format with clear headings.
    """
    response = model.invoke(system_prompt + f"\n\nConversation History:\n\"{conversation}\"")
    return response.content


# ==========================================================
# 4. 전문가 노드
# ==========================================================
def qa_node(state: AgentState):
    print("\n--- Node: QA Specialist ---")
    conversation_history = _get_conversation_history_windowed(state)
    questions = generate_clarifying_question_tool(conversation_history)
    return {
        "messages": [
            ToolMessage(
                name="generate_clarifying_question_tool",
                content=json.dumps(questions, ensure_ascii=False),
                tool_call_id="manual_qa"
            )
        ]
    }


def planner_node(state: AgentState):
    print("\n--- Node: Planning Specialist ---")
    last_user = _get_last_user_message(state)
    plan = create_plan_tool(last_user)
    cleaned = []
    for step in (plan or []):
        if isinstance(step, dict):
            step = {**step}
            step["research"] = bool(step.get("research", True))
            cleaned.append(step)
    return {
        "messages": [
            ToolMessage(
                name="create_plan_tool",
                content=json.dumps(cleaned, ensure_ascii=False),
                tool_call_id="manual_planner"
            )
        ]
    }


def researcher_node(state: AgentState):
    print("\n--- Node: Research Specialist ---")
    plan = []
    for m in reversed(state["messages"]):
        if isinstance(m, ToolMessage) and m.name == "create_plan_tool":
            try:
                plan = json.loads(m.content) or []
            except json.JSONDecodeError:
                plan = []
            break

    conversation_history = _get_conversation_history_windowed(state)
    all_results_en = []
    all_results_ko = []

    def do_search_once(desc: str, lang: str):
        q = _generate_search_query_with_llm(desc, conversation_history, lang=lang)
        print(f"Executing {lang.upper()} search for: '{q}' (step: '{desc[:60]}...')")
        return web_search_tool(q)

    def search_both(desc: str):
        if RESEARCH_LANG_MODE in ("both", "en"):
            all_results_en.extend(do_search_once(desc, "en"))
        if RESEARCH_LANG_MODE in ("both", "ko"):
            all_results_ko.extend(do_search_once(desc, "ko"))

    research_steps = [s for s in plan if s.get("research")]
    if research_steps:
        for step in research_steps:
            search_both(step.get("description", ""))
    elif plan:
        # 플랜은 있지만 research 단계가 없으면 상위 단계 제목으로 검색
        seed = " ".join([str(s.get("title", "")) for s in plan[:3]]).strip() or conversation_history[-200:]
        search_both(seed)
    else:
        search_both(conversation_history)

    combined = merge_and_dedup_results(all_results_en, all_results_ko)
    return {
        "messages": [
            ToolMessage(
                content=json.dumps(combined, ensure_ascii=False),
                name="web_search_tool",
                tool_call_id="manual_researcher"
            )
        ]
    }


def generator_node(state: AgentState):
    print("\n--- Node: Generation Specialist ---")
    conversation_history = _get_conversation_history_windowed(state)
    research_results = []
    plan = []

    found_research = False
    found_plan = False
    for m in reversed(state["messages"]):
        if not found_research and isinstance(m, ToolMessage) and m.name == "web_search_tool":
            try:
                raw_results = json.loads(m.content)
                if isinstance(raw_results, list):
                    research_results = raw_results
            except (json.JSONDecodeError, TypeError):
                research_results = []
            found_research = True

        if not found_plan and isinstance(m, ToolMessage) and m.name == "create_plan_tool":
            try:
                raw_plan = json.loads(m.content)
                if isinstance(raw_plan, list):
                    plan = raw_plan
            except (json.JSONDecodeError, TypeError):
                plan = []
            found_plan = True

        if found_research and found_plan:
            break

    results_str = "\n\n".join(
        [f"Title: {r.get('title', 'N/A')}\nURL: {r.get('url', 'N/A')}\nContent: {r.get('content', 'N/A')}" for r in research_results]
    )
    has_research_plan = bool(plan) and any(step.get("research") for step in plan)

    if not results_str.strip():
        if not has_research_plan:
            response_content = "I'm sorry, I couldn't find any search results for your request. Please try again with different keywords."
            response_type = "search_summary"
        else:
            response_content = "I'm sorry, I couldn't find enough information to create a plan based on your request. Please provide more specific details, and I will try again."
            response_type = "report_draft"
        return {
            "messages": [AIMessage(content=response_content)],
            "response_type": response_type
        }

    if not has_research_plan:
        prompt = f"""
        You are an expert at summarizing search results.
        Based on the user's request and the following research results, provide a concise and factual summary in **English**. Do not add any new information.
        <User Request>
        {conversation_history}
        <Research Results>
        {results_str}
        """
        response_type = "search_summary"
    else:
        prompt = f"""
        You are an expert report writer.
        Based on the user's request and the following research results, write a detailed, structured draft in **English**.
        The draft should be a concrete plan or report, not just a summary.
        <User Request>
        {conversation_history}
        <Research Results>
        {results_str}
        <Instructions>
        - Organize the draft into clear sections that follow the user's request (e.g., background, key findings, analysis, recommendations).
        - Ensure the draft respects the constraints given in the conversation history.
        - Use headings and bullet points to make it easy to read.
        - Be clear and concise.
        - Include factual information only from the research results, and cite the source URL for key claims.
        - If certain information is missing from the research results, state this clearly instead of guessing.
        </Instructions>
        """
        response_type = "report_draft"

    response = model.invoke(prompt)
    return {
        "messages": [AIMessage(content=response.content)],
        "response_type": response_type
    }


# ==========================================================
# 5. 중앙 라우터(PM) 노드
# ==========================================================
def router_node(state: AgentState):
    print("\n--- Node: Central Router (PM) ---")
    msgs = state["messages"]
    last_message = msgs[-1] if msgs else None

    # --- 1. 러닝 서머리 갱신 ---
    updates = {}
    try:
        new_sum = _maybe_update_memory_summary(state)
        if new_sum is not None:
            updates["memory_summary"] = new_sum
    except Exception as e:
        print(f"[summary] skip due to error: {e}")

    # --- 2. '생각' 단계 다음에 실제 라우팅 수행 ---
    if isinstance(last_message, AIMessage) and "Okay, your request is clear" in last_message.content:
        print("-> 'Thinking' step complete. Proceeding to planner.")
        return {**updates, "next_node": "planner"}

    # --- 3. 초안이 생성된 경우: 자체 비평(reflection) ---
    if state.get("response_type") in ["search_summary", "report_draft"]:
        print("-> 초안이 생성되었습니다. 자체 비평을 시작합니다.")

        conversation_history = _get_conversation_history_windowed(state)
        critique = reflect_and_critique_tool(conversation_history)

        # 비평을 바탕으로 재실행 필요 여부 판단
        reflection_judgment = model.invoke(
            f"""
            아래는 에이전트가 생성한 최종 보고서에 대한 비평입니다.
            이 비평이 중대한 오류나 부족함을 지적하여 보고서를 처음부터 다시 작성하거나, 중요한 정보를 추가로 검색해야 할 필요가 있다고 판단되면 'True',
            단순한 제안이나 작은 개선점에 대한 내용이라 현재 상태로도 충분하다고 판단되면 'False'를 반환하세요.
            오직 'True' 또는 'False'만 반환해야 합니다.

            <비평 내용>
            {critique}
            """).content.strip().lower()

        should_re_run = reflection_judgment == "true"
        new_count = state.get("reflection_count", 0) + 1

        if new_count >= 2 and should_re_run:
            print("-> Reflection 횟수 제한 도달. 종료합니다.")
            final_response = f"## 최종 보고서 초안:\n{state['messages'][-1].content}\n\n## 검토 및 제언 (최종):\n{critique}"
            return {
                **updates,
                "messages": [AIMessage(content=final_response)],
                "next_node": "end",
                "reflection_count": new_count
            }

        if should_re_run:
            print(f"-> Critique suggests re-run (count: {new_count}). Routing back to 'planner'.")
            final_response = f"## 재계획 및 재검토 시작...\n\n### 이전 보고서에 대한 피드백:\n{critique}"
            return {
                **updates,
                "messages": [AIMessage(content=final_response)],
                "next_node": "planner",
                "reflection_count": new_count
            }

        print("-> Critique suggests the draft is sufficient. Ending the conversation.")
        final_response = f"## 최종 보고서 초안:\n{state['messages'][-1].content}\n\n## 검토 및 제언:\n{critique}"
        return {
            **updates,
            "messages": [AIMessage(content=final_response)],
            "next_node": "end",
            "reflection_count": new_count
        }

    # --- 4. 사용자로부터 새로운 요청을 받은 경우 ---
    if isinstance(last_message, HumanMessage):
        conversation_history = _get_conversation_history_windowed(state)
        if state.get("clarification_count", 0) >= 2:
            print("-> Clarification limit reached. Proceeding with the request.")
            return {**updates, "next_node": "planner"}
        if is_ambiguous_with_llm(conversation_history):
            updates["clarification_count"] = state.get("clarification_count", 0) + 1
            return {**updates, "next_node": "qa"}

        # 바로 planner로 가지 않고 '생각' 메시지를 남긴 뒤 self-loop
        print("-> Request is specific. Adding a 'thinking' step.")
        return {
            **updates,
            "messages": [AIMessage(content="Okay, your request is clear. I will now create a research plan.")],
            "next_node": "router"
        }

    # --- 5. 도구(Tool) 호출 결과 처리 ---
    if isinstance(last_message, ToolMessage):
        if last_message.name == "generate_clarifying_question_tool":
            return {**updates, "next_node": "end"}
        elif last_message.name == "create_plan_tool":
            return {**updates, "next_node": "researcher"}
        elif last_message.name == "web_search_tool":
            return {**updates, "next_node": "generator"}

    # --- 6. 안전망: 위 조건에 모두 해당하지 않으면 플래너로 보냄 ---
    print("-> No specific routing conditions met. Defaulting to planner.")
    return {**updates, "next_node": "planner"}


# ==========================================================
# 6. 그래프 조립
# ==========================================================
workflow = StateGraph(AgentState)
workflow.add_node("router", router_node)
workflow.add_node("qa", qa_node)
workflow.add_node("planner", planner_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("generator", generator_node)
# reflect 판단은 router에 통합되어 별도 노드가 없다.

workflow.set_entry_point("router")
workflow.add_conditional_edges(
    "router",
    lambda state: state["next_node"],
    {
        "qa": "qa",
        "planner": "planner",
        "researcher": "researcher",
        "generator": "generator",
        "router": "router",  # '생각' 단계 self-loop
        "end": END
    }
)

# 모든 전문가 노드는 작업 후 router에게 보고
workflow.add_edge("planner", "router")
workflow.add_edge("researcher", "router")
workflow.add_edge("generator", "router")
# qa 노드는 사용자 답변을 기다리기 위해 바로 종료
workflow.add_edge("qa", END)

memory = InMemorySaver()
app = workflow.compile(checkpointer=memory)


def save_graph_image(path: str = "workflow_graph.png"):
    """그래프 구조를 PNG로 저장 (pydot + 시스템 graphviz 필요)."""
    try:
        image_bytes = app.get_graph().draw_png()
        with open(path, "wb") as f:
            f.write(image_bytes)
        print(f"Graph visualization saved to '{path}'")
    except Exception as e:
        print(f"[Warn] Could not generate or save graph image: {e}")


# ==========================================================
# 7. 명확화 질문 중복/유사 감지
# ==========================================================
CLARIFY_ROUND_CAP = 2  # thread별 명확화 질문 최대 라운드
clarify_rounds = {}
asked_q_hashes = set()
asked_q_keys = []  # 유사도 비교용 정규화 키


def _normalize_qpayload(payload):
    def norm_text(t):
        t = t.lower()
        t = re.sub(r"\s+", " ", t).strip()
        t = re.sub(r"[^\w\s]", "", t)  # 문장부호 제거
        return t

    if isinstance(payload, list):
        items = []
        for q in payload:
            qt = norm_text(q.get("question", ""))
            choices = sorted(set(norm_text(c) for c in q.get("choices", [])))
            items.append((qt, tuple(choices)))
        items.sort()  # 질문 순서 영향 없게 정렬
        return items
    qt = norm_text(payload.get("question", ""))
    choices = sorted(set(norm_text(c) for c in payload.get("choices", [])))
    return [(qt, tuple(choices))]


def is_duplicate_or_similar_questions(questions_json_str: str, similarity=0.9) -> bool:
    try:
        payload = json.loads(questions_json_str)
    except json.JSONDecodeError:
        return False

    items = _normalize_qpayload(payload)
    key = json.dumps(items, ensure_ascii=False)
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()

    # 1) 완전 동일
    if h in asked_q_hashes:
        return True

    # 2) 유사
    for prev_key in asked_q_keys:
        if difflib.SequenceMatcher(None, prev_key, key).ratio() >= similarity:
            return True

    # 3) 신규 등록
    asked_q_hashes.add(h)
    asked_q_keys.append(key)
    return False


def print_clarifying_questions(questions_list):
    print("Agent: I need to clarify a few things before proceeding. Please answer the following questions:")
    if isinstance(questions_list, dict):
        questions_list = [questions_list]
    if not isinstance(questions_list, list):
        print("\n(Unable to parse questions in a standard format.)")
        return
    for question_data in questions_list:
        question_text = question_data.get("question", "")
        choices_list = question_data.get("choices", [])
        if question_text and isinstance(choices_list, list) and choices_list:
            print(f"\n? {question_text}")
            for i, choice in enumerate(choices_list, start=1):
                print(f"   {i}. {choice}")
    print("\n(Please provide your answers in the next User prompt.)")


# ==========================================================
# 8. 대화형 실행
# ==========================================================
def main():
    save_graph_image()
    config = {"configurable": {"thread_id": "workflow-convo"}}
    print("Agent: Hello! What can I help you with? (type 'quit' to exit)")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Agent: Ending the conversation.")
            break

        events = app.stream(
            {"messages": [HumanMessage(content=user_input)]}, config, stream_mode="values"
        )

        final_message = None
        print("\n--------------------")
        for event in events:
            last_message = event["messages"][-1]
            if isinstance(last_message, ToolMessage):
                print(f"Agent: (Processing step: {last_message.name}...)")
            final_message = last_message

        if isinstance(final_message, AIMessage):
            print("\n[Final Answer]")
            print("Agent:", final_message.content)

        elif isinstance(final_message, ToolMessage) and final_message.name == "generate_clarifying_question_tool":
            tid = config["configurable"].get("thread_id", "default-thread")
            cnt = clarify_rounds.get(tid, 0)
            if cnt >= CLARIFY_ROUND_CAP:
                print("Agent: Clarifying questions limit reached. Proceeding with best effort.")
                print("--------------------")
                continue
            clarify_rounds[tid] = cnt + 1

            if is_duplicate_or_similar_questions(final_message.content):
                print("Agent: (Skipping repeated or highly similar clarifying questions)")
                print("--------------------")
                continue

            try:
                questions_list = json.loads(final_message.content)
            except json.JSONDecodeError:
                print("Agent: (Received invalid clarifying questions payload; skipping)")
                print("--------------------")
                continue

            print_clarifying_questions(questions_list)
            print("--------------------")


if __name__ == "__main__":
    main()
