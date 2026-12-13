"""LLM을 쓰지 않는 순수 헬퍼 함수. 단위 테스트 대상."""

import difflib
import hashlib
import json
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from . import config


# ---------- 텍스트 ----------
def norm_text(s: str) -> str:
    s = (s or "").lower()
    return re.sub(r"\s+", " ", s).strip()


def similar(a: str, b: str) -> float:
    return SequenceMatcher(None, norm_text(a), norm_text(b)).ratio()


def approx_tokens(text: str) -> int:
    """대략 4문자 ≈ 1토큰 가정 (모델 무관 근사치)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.DOTALL)


def strip_json_fence(content: str) -> str:
    """모델이 ```json ... ``` 마크다운으로 감싸 응답한 경우 래퍼를 제거한다."""
    content = (content or "").strip()
    m = _FENCE_RE.match(content)
    return m.group(1).strip() if m else content


def parse_bool(text: str) -> bool:
    """LLM의 'True' / 'true.' / '"True"' 같은 답을 bool로. 판단이 안 되면 False(재작업 안 함)."""
    t = (text or "").strip().strip("`'\" .").lower()
    return t.startswith("true")


# ---------- 검색 결과 ----------
def merge_and_dedup_results(*lists, top_k: int = config.MERGED_TOP_K,
                            title_threshold: float = config.TITLE_DUP_THRESHOLD) -> List[Dict[str, Any]]:
    """여러 검색 결과 리스트를 합치고 URL/제목 유사도로 중복 제거한 뒤 Tavily score 상위 top_k개를 반환."""
    merged, seen_urls = [], set()
    for lst in lists:
        for r in lst or []:
            url = r.get("url") or ""
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            merged.append(r)

    deduped: List[Dict[str, Any]] = []
    for r in merged:
        title = r.get("title") or ""
        if not any(similar(title, k.get("title") or "") > title_threshold for k in deduped):
            deduped.append(r)

    deduped.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return deduped[:top_k]


# ---------- 대화 기록 ----------
def _render(m: BaseMessage) -> Optional[str]:
    if isinstance(m, HumanMessage):
        return f"User: {m.content}"
    if isinstance(m, AIMessage) and not getattr(m, "tool_calls", []):
        return f"Assistant: {m.content}"
    return None


def serialize_history(messages: List[BaseMessage]) -> str:
    """모든 Human/AI 메시지를 직렬화 (요약 트리거 계산용)."""
    return "\n".join(s for s in (_render(m) for m in messages) if s)


def windowed_history(state: Dict[str, Any], budget_tokens: int = config.CONTEXT_BUDGET_TOKENS) -> str:
    """memory_summary(러닝 서머리) + 토큰 예산 안의 최근 대화를 LLM 컨텍스트 문자열로 만든다."""
    recent: List[str] = []
    used = 0
    for m in reversed(state["messages"]):
        s = _render(m)
        if s is None:
            continue
        t = approx_tokens(s)
        if used + t > budget_tokens:
            break
        recent.append(s)
        used += t

    recent_part = "\n".join(reversed(recent)).strip()
    summary_part = (state.get("memory_summary") or "").strip()
    if summary_part and recent_part:
        return f"[SUMMARY]\n{summary_part}\n\n[RECENT]\n{recent_part}"
    return f"[SUMMARY]\n{summary_part}" if summary_part else recent_part


def last_user_message(state: Dict[str, Any]) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


def latest_tool_json(messages: List[BaseMessage], tool_name: str) -> list:
    """가장 최근 tool_name ToolMessage의 JSON 리스트 내용. 없거나 깨졌으면 []."""
    for m in reversed(messages):
        if isinstance(m, ToolMessage) and m.name == tool_name:
            try:
                data = json.loads(m.content)
            except (json.JSONDecodeError, TypeError):
                return []
            return data if isinstance(data, list) else []
    return []


# ---------- 명확화 질문 중복 감지 ----------
def _norm_q(t: str) -> str:
    t = norm_text(t)
    return re.sub(r"[^\w\s]", "", t)


def normalize_question_payload(payload) -> list:
    items = payload if isinstance(payload, list) else [payload]
    out = []
    for q in items:
        if not isinstance(q, dict):
            continue
        qt = _norm_q(q.get("question", ""))
        choices = tuple(sorted({_norm_q(c) for c in q.get("choices", [])}))
        out.append((qt, choices))
    out.sort()  # 질문 순서 영향 없게
    return out


class QuestionDeduper:
    """이전에 했던 명확화 질문과 같거나(해시) 비슷하면(difflib ≥ similarity) 중복으로 판단."""

    def __init__(self, similarity: float = 0.9):
        self.similarity = similarity
        self._hashes: set = set()
        self._keys: List[str] = []

    def is_duplicate(self, questions_json_str: str) -> bool:
        try:
            payload = json.loads(questions_json_str)
        except json.JSONDecodeError:
            return False
        key = json.dumps(normalize_question_payload(payload), ensure_ascii=False)
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        if h in self._hashes:
            return True
        if any(difflib.SequenceMatcher(None, k, key).ratio() >= self.similarity for k in self._keys):
            return True
        self._hashes.add(h)
        self._keys.append(key)
        return False
