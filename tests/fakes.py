"""API 호출 없이 그래프를 끝까지 돌리기 위한 가짜 LLM / 가짜 Tavily."""

import json
from types import SimpleNamespace


class FakeLLM:
    """프롬프트 내용을 보고 정해진 답을 돌려준다. 호출 기록은 self.calls에 남는다."""

    def __init__(self, ambiguous=False, rerun_answers=("False",)):
        self.ambiguous = ambiguous
        self.rerun_answers = list(rerun_answers)
        self.calls = []

    def invoke(self, prompt):
        self.calls.append(prompt)
        p = prompt if isinstance(prompt, str) else str(prompt)
        if "judging the ambiguity" in p:
            out = json.dumps({"is_ambiguous": self.ambiguous, "reason": "fake"})
        elif "proactive assistant" in p:
            out = json.dumps([{"question": "Which topic?", "choices": ["A", "B", "C"]}])
        elif "You are a planner" in p:
            out = "```json\n" + json.dumps([
                {"id": 1, "title": "Find data", "description": "find data", "research": True},
                {"id": 2, "title": "Compare", "description": "compare", "research": True},
            ]) + "\n```"
        elif "search query" in p:
            out = "fake query"
        elif "expert critic" in p:
            out = "## Critique\nNeeds more sources."
        elif "'True'" in p and "'False'" in p:
            out = self.rerun_answers.pop(0) if self.rerun_answers else "False"
        elif "report writer" in p or "summarizing search results" in p:
            out = f"DRAFT #{sum('report writer' in c or 'summarizing' in c for c in self.calls if isinstance(c, str))}"
        else:
            out = "ok"
        return SimpleNamespace(content=out)

    def count(self, needle):
        return sum(needle in c for c in self.calls if isinstance(c, str))


class FakeTavily:
    def __init__(self):
        self.n = 0

    def search(self, query, **kwargs):
        self.n += 1
        return {"results": [
            {"url": f"https://example.com/{self.n}", "title": f"Result {self.n}", "content": "c", "score": 0.5},
            {"url": "https://example.com/shared", "title": "Shared result", "content": "c", "score": 0.9},
        ]}
