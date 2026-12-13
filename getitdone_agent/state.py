from typing import Annotated, List, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], lambda x, y: x + y]
    next_node: str            # router가 결정한 다음 노드
    response_type: str        # 마지막 응답의 종류: "" | "thinking" | "search_summary" | "report_draft"
    memory_summary: str       # 오래된 대화를 요약한 러닝 서머리
    clarification_count: int  # 명확화 질문 횟수 (상한 MAX_CLARIFICATIONS)
    reflection_count: int     # 리플렉션 횟수 (상한 MAX_REFLECTIONS)
    router_loop_count: int    # 한 턴 안의 router 호출 횟수 (상한 MAX_ROUTER_LOOPS)
