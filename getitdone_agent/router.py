"""중앙 라우터(PM). 모든 노드가 여기로 돌아오고, 상태를 보고 다음 노드를 정한다.

이전 버전(reflectandagent.py)에서 고친 점
- '생각' 단계를 특정 문자열("Okay, your request is clear") 대신 response_type="thinking" 상태값으로 판단
- 초안이 끝난 뒤에도 response_type이 남아 있어, 재계획 직후나 다음 질문에서 곧바로 리플렉션이 다시 도는 버그 수정
  → 리플렉션은 '방금 generator가 초안을 낸 경우'에만 하고, 끝나거나 재계획할 때 상태를 초기화
- 리포트가 끝나면 clarification/reflection 횟수를 초기화해 같은 대화의 다음 질문이 이전 횟수의 영향을 받지 않게 함
- 선언만 돼 있던 router_loop_count로 한 턴 안의 무한 루프 안전망 구현
- True/False 판정을 'True.' 같은 변형에도 견디게 파싱
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config, memory, tools
from .utils import windowed_history

DRAFT_TYPES = ("search_summary", "report_draft")
THINKING_MESSAGE = "Okay, your request is clear. I will now create a research plan."

# 리포트 한 건이 끝나면 다음 질문을 위해 되돌릴 상태
_RESET_AFTER_REPORT = {"response_type": "", "clarification_count": 0, "reflection_count": 0}

TOOL_NEXT = {
    "generate_clarifying_question_tool": "end",   # 사용자 답변을 기다린다
    "create_plan_tool": "researcher",
    "web_search_tool": "generator",
}


def make_router(enable_reflection: bool = True):
    """enable_reflection=False면 초안을 비평 없이 바로 최종 답으로 낸다 (평가 비교용)."""

    def router_node(state):
        print("\n--- Node: Central Router (PM) ---")
        msgs = state["messages"]
        last = msgs[-1] if msgs else None
        updates = {}

        # --- 0. 턴 단위 루프 카운터 / 안전망 ---
        loops = 1 if isinstance(last, HumanMessage) else state.get("router_loop_count", 0) + 1
        updates["router_loop_count"] = loops
        if loops > config.MAX_ROUTER_LOOPS:
            print("-> Router loop limit reached. Ending this turn.")
            return {**updates, **_RESET_AFTER_REPORT, "next_node": "end",
                    "messages": [AIMessage(content="Sorry, I couldn't finish this request. Please try rephrasing it.")]}

        # --- 1. 러닝 서머리 갱신 ---
        try:
            new_sum = memory.maybe_update_memory_summary(state)
            if new_sum is not None:
                updates["memory_summary"] = new_sum
        except Exception as e:
            print(f"[summary] skip due to error: {e}")

        # --- 2. '생각' 단계 다음 → planner ---
        if isinstance(last, AIMessage) and state.get("response_type") == "thinking":
            print("-> 'Thinking' step complete. Proceeding to planner.")
            return {**updates, "response_type": "", "next_node": "planner"}

        # --- 3. generator가 방금 초안을 낸 경우: 자체 비평(reflection) ---
        if isinstance(last, AIMessage) and state.get("response_type") in DRAFT_TYPES:
            draft = last.content
            if not enable_reflection:
                print("-> Reflection disabled. Returning the draft as final.")
                return {**updates, **_RESET_AFTER_REPORT, "next_node": "end",
                        "messages": [AIMessage(content=f"## 최종 보고서 초안:\n{draft}")]}

            print("-> 초안이 생성되었습니다. 자체 비평을 시작합니다.")
            critique = tools.reflect_and_critique_tool(windowed_history(state))
            should_re_run = tools.judge_needs_rerun(critique)
            new_count = state.get("reflection_count", 0) + 1

            if should_re_run and new_count < config.MAX_REFLECTIONS:
                print(f"-> Critique suggests re-run (count: {new_count}). Routing back to 'planner'.")
                return {**updates, "response_type": "", "reflection_count": new_count, "next_node": "planner",
                        "messages": [AIMessage(content=f"## 재계획 및 재검토 시작...\n\n### 이전 보고서에 대한 피드백:\n{critique}")]}

            suffix = " (최종)" if should_re_run else ""
            print("-> Reflection limit reached." if should_re_run else "-> Draft is sufficient. Ending.")
            return {**updates, **_RESET_AFTER_REPORT, "next_node": "end",
                    "messages": [AIMessage(content=f"## 최종 보고서 초안:\n{draft}\n\n## 검토 및 제언{suffix}:\n{critique}")]}

        # --- 4. 사용자 입력 ---
        if isinstance(last, HumanMessage):
            if state.get("clarification_count", 0) >= config.MAX_CLARIFICATIONS:
                print("-> Clarification limit reached. Proceeding with the request.")
                return {**updates, "next_node": "planner"}
            if tools.is_ambiguous_with_llm(windowed_history(state)):
                return {**updates, "clarification_count": state.get("clarification_count", 0) + 1, "next_node": "qa"}
            # 바로 planner로 가지 않고 '생각' 메시지를 남긴 뒤 self-loop
            print("-> Request is specific. Adding a 'thinking' step.")
            return {**updates, "response_type": "thinking", "next_node": "router",
                    "messages": [AIMessage(content=THINKING_MESSAGE)]}

        # --- 5. 도구 결과 ---
        if isinstance(last, ToolMessage) and last.name in TOOL_NEXT:
            return {**updates, "next_node": TOOL_NEXT[last.name]}

        # --- 6. 안전망 ---
        print("-> No specific routing conditions met. Defaulting to planner.")
        return {**updates, "next_node": "planner"}

    return router_node
