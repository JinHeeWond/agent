"""긴 대화의 오래된 구간을 러닝 서머리로 축약한다."""

from typing import Any, Dict, Optional

from . import config, llm
from .utils import approx_tokens, serialize_history


def maybe_update_memory_summary(state: Dict[str, Any]) -> Optional[str]:
    """대화가 SUMMARIZE_AT_TOKENS를 넘으면 앞쪽 60%를 요약해 memory_summary에 누적. 갱신 없으면 None."""
    full = serialize_history(state["messages"])
    if approx_tokens(full) < config.SUMMARIZE_AT_TOKENS:
        return None

    old_chunk = full[: max(1, len(full) * 6 // 10)]
    prompt = f"""
당신은 대화 러닝 서머리 요약기입니다.
아래 '오래된 대화'를 읽고, 앞으로의 작업에 필요한 핵심만 한국어로 간결하게 요약하세요.
- 사용자 선호/제약(예산, 일정, 선호 스타일)
- 이미 내려진 결정/합의
- 해결된/미해결 이슈, 액션아이템
- 불필요한 잡담/중복 제거
- {config.SUMMARY_MAX_TOKENS} 토큰 이내 목표

[오래된 대화]
{old_chunk}
"""
    try:
        summary = llm.get_model().invoke(prompt).content.strip()
    except Exception:
        summary = ""

    prev = (state.get("memory_summary") or "").strip()
    new_summary = (prev + "\n" + summary).strip() if summary else prev
    return new_summary or None
