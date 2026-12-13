"""대화형 실행: python -m getitdone_agent  (--no-reflection 으로 리플렉션 끄기)"""

import argparse
import contextlib
import io
import json
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config
from .graph import build_graph, save_graph_image
from .utils import QuestionDeduper


def print_clarifying_questions(questions_list):
    print("Agent: I need to clarify a few things before proceeding. Please answer the following questions:")
    if isinstance(questions_list, dict):
        questions_list = [questions_list]
    if not isinstance(questions_list, list):
        print("\n(Unable to parse questions in a standard format.)")
        return
    for q in questions_list:
        text, choices = q.get("question", ""), q.get("choices", [])
        if text and isinstance(choices, list) and choices:
            print(f"\n? {text}")
            for i, choice in enumerate(choices, start=1):
                print(f"   {i}. {choice}")
    print("\n(Please provide your answers in the next User prompt.)")


def _trace(node: str, out: dict):
    """노드가 끝날 때마다 한 줄씩 진행 상황을 보여준다 (데모용 간결 출력)."""
    p = lambda s: print(s, file=sys.__stdout__, flush=True)  # noqa: E731
    if node == "router":
        nxt = out.get("next_node")
        if out.get("response_type") == "thinking":
            p("  [router]     request is specific -> thinking step")
        elif nxt == "end" and out.get("messages"):
            p("  [router]     reflection: draft accepted -> done" if "검토" in out["messages"][-1].content
              else "  [router]     done")
        elif nxt == "planner" and out.get("reflection_count"):
            p("  [router]     reflection: major gaps found -> re-plan")
        else:
            p(f"  [router]     -> {nxt}")
        return
    msg = out["messages"][-1]
    if node == "planner":
        plan = json.loads(msg.content)
        p(f"  [planner]    {len(plan)}-step research plan")
        for s in plan:
            p(f"                 {s.get('id')}. {s.get('title')}")
    elif node == "researcher":
        p(f"  [researcher] {len(json.loads(msg.content))} unique sources after dedup")
    elif node == "generator":
        p(f"  [generator]  draft written ({len(msg.content):,} chars)")
    elif node == "qa":
        p("  [qa]         request is ambiguous -> clarifying questions")


def main():
    parser = argparse.ArgumentParser(description="Get(it)Done research agent")
    parser.add_argument("--no-reflection", action="store_true", help="초안을 비평 없이 바로 출력")
    parser.add_argument("--verbose", action="store_true", help="프롬프트·검색어 등 내부 로그까지 출력")
    parser.add_argument("--save-graph", action="store_true", help="docs/workflow_graph.png 다시 그리기")
    args = parser.parse_args()

    app = build_graph(enable_reflection=not args.no_reflection)
    if args.save_graph:
        save_graph_image(app)

    config_ = {"configurable": {"thread_id": "workflow-convo"}}
    deduper = QuestionDeduper()
    clarify_rounds = 0
    print(f"Agent ({config.GEMINI_MODEL}): Hello! What can I help you with? (type 'quit' to exit)")

    while True:
        user_input = input("User: ")
        if user_input.lower() in ("quit", "exit", "q"):
            print("Agent: Ending the conversation.")
            break

        print("\n--------------------")
        quiet = contextlib.nullcontext() if args.verbose else contextlib.redirect_stdout(io.StringIO())
        with quiet:
            for update in app.stream({"messages": [HumanMessage(content=user_input)]}, config_, stream_mode="updates"):
                for node, out in update.items():
                    if out and not args.verbose:
                        _trace(node, out)
        final_message = app.get_state(config_).values["messages"][-1]

        if isinstance(final_message, AIMessage):
            clarify_rounds = 0
            print("\n[Final Answer]")
            print("Agent:", final_message.content)
        elif isinstance(final_message, ToolMessage) and final_message.name == "generate_clarifying_question_tool":
            if clarify_rounds >= config.MAX_CLARIFICATIONS:
                print("Agent: Clarifying questions limit reached. Proceeding with best effort.")
            elif deduper.is_duplicate(final_message.content):
                print("Agent: (Skipping repeated or highly similar clarifying questions)")
            else:
                clarify_rounds += 1
                try:
                    print_clarifying_questions(json.loads(final_message.content))
                except json.JSONDecodeError:
                    print("Agent: (Received invalid clarifying questions payload; skipping)")
        print("--------------------")


if __name__ == "__main__":
    main()
