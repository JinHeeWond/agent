"""라우터 분기 단위 테스트 + 가짜 LLM으로 그래프 전체를 돌리는 통합 테스트."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from getitdone_agent import build_graph, config
from getitdone_agent.router import THINKING_MESSAGE, make_router


def _state(*messages, **extra):
    base = {"messages": list(messages), "response_type": "", "memory_summary": "",
            "clarification_count": 0, "reflection_count": 0, "router_loop_count": 0}
    base.update(extra)
    return base


# ---------- 단위: 분기 ----------
def test_ambiguous_request_goes_to_qa(fake_llm):
    fake_llm.ambiguous = True
    out = make_router()(_state(HumanMessage("Write a report")))
    assert out["next_node"] == "qa" and out["clarification_count"] == 1


def test_clear_request_adds_thinking_step(fake_llm):
    out = make_router()(_state(HumanMessage("Compare EV sales in Korea and Japan in 2025")))
    assert out["next_node"] == "router" and out["response_type"] == "thinking"
    assert out["messages"][0].content == THINKING_MESSAGE


def test_thinking_step_goes_to_planner_by_state_not_string(fake_llm):
    out = make_router()(_state(HumanMessage("q"), AIMessage("any text"), response_type="thinking"))
    assert out["next_node"] == "planner" and out["response_type"] == ""


def test_clarification_cap_skips_ambiguity_check(fake_llm):
    fake_llm.ambiguous = True
    out = make_router()(_state(HumanMessage("still vague"), clarification_count=config.MAX_CLARIFICATIONS))
    assert out["next_node"] == "planner"
    assert fake_llm.count("judging the ambiguity") == 0


def test_tool_results_route_to_next_specialist(fake_llm):
    r = make_router()
    assert r(_state(ToolMessage("[]", name="create_plan_tool", tool_call_id="1")))["next_node"] == "researcher"
    assert r(_state(ToolMessage("[]", name="web_search_tool", tool_call_id="1")))["next_node"] == "generator"
    assert r(_state(ToolMessage("[]", name="generate_clarifying_question_tool", tool_call_id="1")))["next_node"] == "end"


def test_plan_after_rerun_goes_to_researcher_not_reflection(fake_llm):
    """버그 회귀 테스트: 재계획 직후 response_type이 남아 있어도 리플렉션이 다시 돌면 안 된다."""
    out = make_router()(_state(ToolMessage("[]", name="create_plan_tool", tool_call_id="1"),
                               response_type="report_draft", reflection_count=1))
    assert out["next_node"] == "researcher"
    assert fake_llm.count("expert critic") == 0


def test_reflection_rerun_then_cap(fake_llm):
    r = make_router()
    fake_llm.rerun_answers = ["True"]
    out = r(_state(HumanMessage("q"), AIMessage("draft"), response_type="report_draft"))
    assert out["next_node"] == "planner" and out["reflection_count"] == 1 and out["response_type"] == ""

    fake_llm.rerun_answers = ["True"]
    out = r(_state(HumanMessage("q"), AIMessage("draft2"), response_type="report_draft", reflection_count=1))
    assert out["next_node"] == "end" and "(최종)" in out["messages"][0].content
    assert out["reflection_count"] == 0 and out["clarification_count"] == 0  # 다음 질문을 위해 초기화


def test_reflection_disabled_returns_draft_without_critique(fake_llm):
    out = make_router(enable_reflection=False)(_state(HumanMessage("q"), AIMessage("draft"), response_type="report_draft"))
    assert out["next_node"] == "end" and "draft" in out["messages"][0].content
    assert fake_llm.count("expert critic") == 0


def test_router_loop_cap_ends_turn(fake_llm):
    out = make_router()(_state(ToolMessage("[]", name="create_plan_tool", tool_call_id="1"),
                               router_loop_count=config.MAX_ROUTER_LOOPS))
    assert out["next_node"] == "end"


def test_new_human_message_resets_loop_counter(fake_llm):
    out = make_router()(_state(HumanMessage("Compare A and B"), router_loop_count=17))
    assert out["router_loop_count"] == 1


# ---------- 통합: 그래프 전체 ----------
CFG = {"configurable": {"thread_id": "t"}}
Q1 = "Compare EV sales in Korea and Japan in 2025 for an investor memo."
Q2 = "Now do the same for battery makers."


def _turn(app, fake, text):
    n0 = len(fake.calls)
    state = app.invoke({"messages": [HumanMessage(text)]}, CFG)
    calls = fake.calls[n0:]
    return state, {k: sum(k in c for c in calls if isinstance(c, str))
                   for k in ("You are a planner", "search query", "report writer", "expert critic")}


def test_full_run_plan_search_draft_reflect(fake_llm):
    state, c = _turn(build_graph(), fake_llm, Q1)
    assert c == {"You are a planner": 1, "search query": 4, "report writer": 1, "expert critic": 1}
    assert state["messages"][-1].content.startswith("## 최종 보고서 초안:\nDRAFT")


def test_rerun_actually_researches_and_writes_again(fake_llm):
    """버그 회귀 테스트: 이전 버전은 재계획 후 검색·작성 없이 플랜 JSON을 최종 보고서로 냈다."""
    fake_llm.rerun_answers = ["True", "False"]
    state, c = _turn(build_graph(), fake_llm, Q1)
    assert c["You are a planner"] == 2 and c["report writer"] == 2 and c["search query"] == 8
    final = state["messages"][-1].content
    assert "DRAFT #2" in final and '"id": 1' not in final


def test_second_question_in_same_session_runs_full_pipeline(fake_llm):
    """버그 회귀 테스트: 이전 버전은 두 번째 질문부터 검색 없이 질문 자체를 보고서로 냈다."""
    app = build_graph()
    _turn(app, fake_llm, Q1)
    state, c = _turn(app, fake_llm, Q2)
    assert c["You are a planner"] == 1 and c["report writer"] == 1
    assert Q2 not in state["messages"][-1].content.split("## 검토 및 제언")[0]


def test_ambiguous_then_answer_flow(fake_llm):
    app = build_graph()
    fake_llm.ambiguous = True
    state = app.invoke({"messages": [HumanMessage("Write a report")]}, CFG)
    last = state["messages"][-1]
    assert isinstance(last, ToolMessage) and json.loads(last.content)[0]["question"] == "Which topic?"

    fake_llm.ambiguous = False
    state = app.invoke({"messages": [HumanMessage("EV market in Korea, for executives")]}, CFG)
    assert state["messages"][-1].content.startswith("## 최종 보고서 초안")
