import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from getitdone_agent import llm  # noqa: E402
from tests.fakes import FakeLLM, FakeTavily  # noqa: E402


@pytest.fixture
def fake_llm(monkeypatch):
    """모든 LLM/검색 호출을 가짜로 바꾼다. fake.ambiguous / fake.rerun_answers로 동작 조절."""
    fake = FakeLLM()
    tavily = FakeTavily()
    monkeypatch.setattr(llm, "get_model", lambda: fake)
    monkeypatch.setattr(llm, "get_json_model", lambda: fake)
    monkeypatch.setattr(llm, "get_tavily", lambda: tavily)
    return fake
