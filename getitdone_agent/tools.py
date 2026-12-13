"""LLM·검색을 호출하는 도구 함수. (프롬프트는 최종 노트북 버전 그대로)"""

import json
from typing import Any, Dict, List, Optional

from . import config, llm
from .utils import parse_bool, strip_json_fence


def is_ambiguous_with_llm(query: str) -> bool:
    """대화 전체를 보고 사용자의 요청이 모호한지 LLM으로 판단한다."""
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
        response = llm.get_json_model().invoke(system_prompt + f"\n\nConversation History:\n\"{query}\"")
        result = json.loads(strip_json_fence(response.content))
        is_ambiguous = bool(result.get("is_ambiguous", True))
        print(f"Decision: Ambiguous = {is_ambiguous} (Reason: {result.get('reason', 'No reason provided.')})")
        return is_ambiguous
    except Exception as e:
        print(f"Error during ambiguity check: {e}")
        return True  # 오류 시 안전하게 QA 노드로 보냄


def generate_search_query(plan_description: str, conversation_history: str, lang: str = "en") -> str:
    """리서치 단계 + 대화 기록을 짧은 검색어(lang: "en" | "ko")로 바꾼다."""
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
    response = llm.get_model().invoke(
        system_prompt + f"\n\nPlan/Step: \"{plan_description}\"\nConversation: \"{conversation_history}\""
    )
    optimized_query = (response.content or "").strip()
    print(f"Decision: Optimized query ({lang}) = '{optimized_query}'")
    return optimized_query


def generate_clarifying_question_tool(query: str) -> List[dict]:
    """요청이 모호할 때 객관식 명확화 질문을 만든다."""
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
    try:
        response = llm.get_json_model().invoke(system_prompt + "\n\n" + f'userInput: "{query}"')
        return json.loads(strip_json_fence(response.content))
    except json.JSONDecodeError as e:
        print(f"[Warn] JSON parsing failed: {e}")
        return [{"question": "What additional information can you provide to clarify your request?",
                 "choices": ["Purpose", "Target audience", "Budget", "Duration"]}]
    except Exception as e:
        print(f"[Warn] Unexpected error occurred: {e}")
        return [{"question": f"An error occurred while processing your request. (Error: {e})", "choices": ["Yes", "No"]}]


def create_plan_tool(query: str) -> Optional[List[Dict[str, Any]]]:
    """명확해진 요청을 최대 10단계의 JSON 리서치 플랜으로 만든다."""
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
    try:
        response = llm.get_json_model().invoke(system_prompt + f"\n\nUser Request: \"{query}\"")
        plan = json.loads(strip_json_fence(response.content))
    except (json.JSONDecodeError, ValueError) as e:
        print(f"[Warn] create_plan_tool failed to return valid JSON: {e}")
        return None
    return plan[:10] if isinstance(plan, list) else None


def web_search_tool(query: str) -> List[Dict[str, Any]]:
    print(f"\n[Tool Call] web_search_tool: '{query}'")
    try:
        results = llm.get_tavily().search(query, search_depth="advanced", max_results=config.SEARCH_MAX_RESULTS)
        return results.get("results", []) or []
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
    return llm.get_model().invoke(system_prompt + f"\n\nConversation History:\n\"{conversation}\"").content


def judge_needs_rerun(critique: str) -> bool:
    """비평이 '처음부터 다시/추가 검색 필요' 수준이면 True."""
    answer = llm.get_model().invoke(
        f"""
        아래는 에이전트가 생성한 최종 보고서에 대한 비평입니다.
        이 비평이 중대한 오류나 부족함을 지적하여 보고서를 처음부터 다시 작성하거나, 중요한 정보를 추가로 검색해야 할 필요가 있다고 판단되면 'True',
        단순한 제안이나 작은 개선점에 대한 내용이라 현재 상태로도 충분하다고 판단되면 'False'를 반환하세요.
        오직 'True' 또는 'False'만 반환해야 합니다.

        <비평 내용>
        {critique}
        """
    ).content
    return parse_bool(answer)
