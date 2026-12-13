"""전문가 노드: qa / planner / researcher / generator. 작업이 끝나면 router에게 보고한다."""

import json

from langchain_core.messages import AIMessage, ToolMessage

from . import config, tools
from .utils import last_user_message, latest_tool_json, merge_and_dedup_results, windowed_history


def qa_node(state):
    print("\n--- Node: QA Specialist ---")
    questions = tools.generate_clarifying_question_tool(windowed_history(state))
    return {"messages": [ToolMessage(name="generate_clarifying_question_tool",
                                     content=json.dumps(questions, ensure_ascii=False),
                                     tool_call_id="manual_qa")]}


def planner_node(state):
    print("\n--- Node: Planning Specialist ---")
    plan = tools.create_plan_tool(last_user_message(state))
    cleaned = [{**s, "research": bool(s.get("research", True))} for s in (plan or []) if isinstance(s, dict)]
    return {"messages": [ToolMessage(name="create_plan_tool",
                                     content=json.dumps(cleaned, ensure_ascii=False),
                                     tool_call_id="manual_planner")]}


def researcher_node(state):
    print("\n--- Node: Research Specialist ---")
    plan = latest_tool_json(state["messages"], "create_plan_tool")
    history = windowed_history(state)
    results_en, results_ko = [], []

    def search_both(desc: str):
        if config.RESEARCH_LANG_MODE in ("both", "en"):
            results_en.extend(tools.web_search_tool(tools.generate_search_query(desc, history, "en")))
        if config.RESEARCH_LANG_MODE in ("both", "ko"):
            results_ko.extend(tools.web_search_tool(tools.generate_search_query(desc, history, "ko")))

    research_steps = [s for s in plan if s.get("research")]
    if research_steps:
        for step in research_steps:
            search_both(step.get("description", ""))
    elif plan:
        # 플랜은 있지만 research 단계가 없으면 상위 단계 제목으로 검색
        seed = " ".join(str(s.get("title", "")) for s in plan[:3]).strip() or history[-200:]
        search_both(seed)
    else:
        search_both(history)

    combined = merge_and_dedup_results(results_en, results_ko)
    return {"messages": [ToolMessage(name="web_search_tool",
                                     content=json.dumps(combined, ensure_ascii=False),
                                     tool_call_id="manual_researcher")]}


def generator_node(state):
    print("\n--- Node: Generation Specialist ---")
    from . import llm

    history = windowed_history(state)
    research_results = latest_tool_json(state["messages"], "web_search_tool")
    plan = latest_tool_json(state["messages"], "create_plan_tool")

    results_str = "\n\n".join(
        f"Title: {r.get('title', 'N/A')}\nURL: {r.get('url', 'N/A')}\nContent: {r.get('content', 'N/A')}"
        for r in research_results
    )
    has_research_plan = bool(plan) and any(step.get("research") for step in plan)

    if not results_str.strip():
        if not has_research_plan:
            content = "I'm sorry, I couldn't find any search results for your request. Please try again with different keywords."
            rtype = "search_summary"
        else:
            content = ("I'm sorry, I couldn't find enough information to create a plan based on your request. "
                       "Please provide more specific details, and I will try again.")
            rtype = "report_draft"
        return {"messages": [AIMessage(content=content)], "response_type": rtype}

    if not has_research_plan:
        prompt = f"""
        You are an expert at summarizing search results.
        Based on the user's request and the following research results, provide a concise and factual summary in **English**. Do not add any new information.
        <User Request>
        {history}
        <Research Results>
        {results_str}
        """
        rtype = "search_summary"
    else:
        prompt = f"""
        You are an expert report writer.
        Based on the user's request and the following research results, write a detailed, structured draft in **English**.
        The draft should be a concrete plan or report, not just a summary.
        <User Request>
        {history}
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
        rtype = "report_draft"

    response = llm.get_model().invoke(prompt)
    return {"messages": [AIMessage(content=response.content)], "response_type": rtype}
