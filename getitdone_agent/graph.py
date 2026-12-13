from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from .nodes import generator_node, planner_node, qa_node, researcher_node
from .router import make_router
from .state import AgentState


def build_graph(enable_reflection: bool = True, checkpointer=None):
    """Central Router 그래프를 만든다. checkpointer를 안 주면 InMemorySaver를 쓴다."""
    workflow = StateGraph(AgentState)
    workflow.add_node("router", make_router(enable_reflection))
    workflow.add_node("qa", qa_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("generator", generator_node)

    workflow.set_entry_point("router")
    workflow.add_conditional_edges(
        "router",
        lambda state: state["next_node"],
        {"qa": "qa", "planner": "planner", "researcher": "researcher",
         "generator": "generator", "router": "router", "end": END},
    )
    # 모든 전문가 노드는 작업 후 router에게 보고
    for node in ("planner", "researcher", "generator"):
        workflow.add_edge(node, "router")
    # qa는 사용자 답변을 기다리기 위해 바로 종료
    workflow.add_edge("qa", END)

    return workflow.compile(checkpointer=checkpointer or InMemorySaver())


def save_graph_image(app, path: str = "docs/workflow_graph.png"):
    """그래프 구조를 PNG로 저장 (pydot + 시스템 graphviz 필요)."""
    try:
        with open(path, "wb") as f:
            f.write(app.get_graph().draw_png())
        print(f"Graph visualization saved to '{path}'")
    except Exception as e:
        print(f"[Warn] Could not generate or save graph image: {e}")
