import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from getitdone_agent.utils import (
    QuestionDeduper, latest_tool_json, merge_and_dedup_results, parse_bool, strip_json_fence, windowed_history,
)


def test_strip_json_fence_variants():
    assert strip_json_fence('```json\n[1, 2]\n```') == "[1, 2]"
    assert strip_json_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_json_fence('  [1]  ') == "[1]"
    # 이전 구현(str.strip("```json"))은 문자 집합으로 지워서 끝의 'n','o','s','j'까지 잘렸다
    assert strip_json_fence('```json\n"json"\n```') == '"json"'


def test_parse_bool_tolerates_llm_formatting():
    for s in ["True", "true", "True.", '"True"', "  TRUE\n", "`true`"]:
        assert parse_bool(s) is True
    for s in ["False", "false.", "", "I think it is fine", None]:
        assert parse_bool(s) is False


def test_merge_dedups_by_url_and_similar_title_and_sorts():
    a = [{"url": "u1", "title": "Korea EV sales 2025", "score": 0.3},
         {"url": "u2", "title": "Japan EV market", "score": 0.9}]
    b = [{"url": "u1", "title": "dup url", "score": 1.0},
         {"url": "u3", "title": "Korea EV Sales 2025!", "score": 0.5},
         {"url": "", "title": "no url", "score": 1.0}]
    out = merge_and_dedup_results(a, b)
    assert [r["url"] for r in out] == ["u2", "u1"]


def test_merge_keeps_top_k():
    words = ["apple", "zebra", "quantum", "harbor", "violin", "glacier", "pepper", "rocket", "saturn", "lumber",
             "mosaic", "falcon", "tundra", "biscuit", "neon", "orchid", "canyon", "walrus", "jasmine", "kettle"]
    many = [{"url": f"u{i}", "title": w, "score": i} for i, w in enumerate(words)]
    out = merge_and_dedup_results(many, top_k=8)
    assert len(out) == 8 and out[0]["score"] == 19


def test_windowed_history_respects_budget_and_skips_tool_messages():
    state = {"messages": [HumanMessage("x" * 400), ToolMessage("t", name="web_search_tool", tool_call_id="1"),
                          AIMessage("short"), HumanMessage("last")], "memory_summary": "S"}
    out = windowed_history(state, budget_tokens=20)
    assert out.startswith("[SUMMARY]\nS")
    assert "Assistant: short" in out and "User: last" in out
    assert "x" * 50 not in out and "t" not in out.split("[RECENT]")[1].replace("Assistant: short", "").replace("User: last", "")


def test_latest_tool_json_picks_most_recent_and_handles_garbage():
    msgs = [ToolMessage(json.dumps([1]), name="create_plan_tool", tool_call_id="a"),
            ToolMessage(json.dumps([2]), name="create_plan_tool", tool_call_id="b")]
    assert latest_tool_json(msgs, "create_plan_tool") == [2]
    assert latest_tool_json([ToolMessage("{bad", name="x", tool_call_id="c")], "x") == []
    assert latest_tool_json([], "x") == []


def test_question_deduper_exact_reordered_and_new():
    d = QuestionDeduper()
    q1 = [{"question": "Who is the audience?", "choices": ["Execs", "Engineers"]},
          {"question": "What topic?", "choices": ["A", "B"]}]
    assert d.is_duplicate(json.dumps(q1)) is False
    assert d.is_duplicate(json.dumps(list(reversed(q1)))) is True          # 순서만 바뀜
    assert d.is_duplicate(json.dumps([{"question": "Who is the audience??", "choices": ["Execs", "Engineers"]},
                                      {"question": "What topic", "choices": ["B", "A"]}])) is True  # 문장부호/선택지 순서
    assert d.is_duplicate(json.dumps([{"question": "What is your budget range?", "choices": ["<1M", "1-5M"]}])) is False
