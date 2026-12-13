"""리플렉션 적용 전/후 보고서 품질 비교.

같은 실행 안에서 '첫 번째 초안(리플렉션 전)'과 '최종 초안(리플렉션 후)'을 꺼내 비교한다.
같은 질문·같은 검색 결과에서 출발하므로 차이는 리플렉션 루프에서만 생긴다.
리플렉션이 "충분하다"고 판단하면 두 초안은 같아지고, 그 경우는 '재작업 없음'으로 집계한다.

평가는 LLM-as-judge 두 가지:
  1) 절대 평가: 관련성 / 완결성 / 근거성(출처 인용) / 구조 각 1~5점
  2) 쌍대 비교: 두 초안 중 더 나은 쪽 선택 (위치 편향을 줄이려고 A/B 순서를 무작위로 섞음)

실행:
    python -m eval.run_eval                  # eval/questions.json 전체
    python -m eval.run_eval --limit 3        # 앞의 3개만 (빠른 확인)
    EVAL_JUDGE_MODEL=gemini-pro-latest python -m eval.run_eval

결과: eval/results/results.jsonl, eval/results/summary.md
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from getitdone_agent import build_graph, config, llm
from getitdone_agent.utils import strip_json_fence

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"

CRITERIA = ["relevance", "completeness", "groundedness", "structure"]

POINTWISE_PROMPT = """You are a strict evaluator of research reports written by an AI agent.
Score the REPORT for the USER REQUEST on each criterion from 1 (very poor) to 5 (excellent):
- relevance: does it answer exactly what was asked, for the stated audience?
- completeness: are the important aspects covered, with no major gaps?
- groundedness: are key claims tied to cited source URLs, and does it avoid unsupported specifics?
- structure: is it well organized and easy to scan?

Return ONLY JSON: {{"relevance": int, "completeness": int, "groundedness": int, "structure": int, "comment": "one sentence"}}

<USER REQUEST>
{question}
</USER REQUEST>
<REPORT>
{report}
</REPORT>"""

PAIRWISE_PROMPT = """You compare two research reports written for the same request.
Pick the report that better serves the user overall (relevance, completeness, grounding in cited sources, clarity).
Length alone is not quality. If they are essentially equal, answer "tie".

Return ONLY JSON: {{"winner": "A" | "B" | "tie", "reason": "one sentence"}}

<USER REQUEST>
{question}
</USER REQUEST>
<REPORT A>
{a}
</REPORT A>
<REPORT B>
{b}
</REPORT B>"""


def _judge_model():
    import os
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("EVAL_JUDGE_MODEL", config.GEMINI_MODEL),
        response_mime_type="application/json",
        temperature=0,
        google_api_key=llm._require("GOOGLE_API_KEY"),
    )


def _ask_json(judge, prompt, retries=3):
    for attempt in range(retries):
        try:
            return json.loads(strip_json_fence(judge.invoke(prompt).content))
        except Exception as e:  # 형식 오류·일시적 API 오류
            if attempt == retries - 1:
                raise
            print(f"   judge retry ({e})")
            time.sleep(2 * (attempt + 1))


def run_agent(question: str, idx: int):
    """리플렉션을 켠 그래프를 한 번 돌려 generator가 낸 초안들을 순서대로 모은다."""
    app = build_graph(enable_reflection=True)
    cfg = {"configurable": {"thread_id": f"eval-{idx}"}}
    # 명확화 질문 단계를 건너뛰어 두 조건이 같은 경로를 타게 한다
    inputs = {"messages": [HumanMessage(question)], "clarification_count": config.MAX_CLARIFICATIONS}

    drafts, t0, t_first = [], time.time(), None
    for update in app.stream(inputs, cfg, stream_mode="updates"):
        out = update.get("generator")
        if out:
            drafts.append(out["messages"][-1].content)
            t_first = t_first or time.time()
    return drafts, (t_first or time.time()) - t0, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sleep", type=float, default=0.0, help="질문 사이 대기(초). 무료 티어 rate limit 대응")
    args = ap.parse_args()

    questions = json.loads((ROOT / "questions.json").read_text())[: args.limit]
    RESULTS.mkdir(exist_ok=True)
    rng = random.Random(args.seed)
    judge = _judge_model()
    rows = []

    for i, q in enumerate(questions):
        print(f"\n[{i + 1}/{len(questions)}] {q}")
        drafts, t_first, t_total = run_agent(q, i)
        if not drafts:
            print("   (초안이 생성되지 않아 건너뜀)")
            continue
        before, after = drafts[0], drafts[-1]
        rerun = len(drafts) > 1

        s_before = _ask_json(judge, POINTWISE_PROMPT.format(question=q, report=before))
        s_after = s_before if not rerun else _ask_json(judge, POINTWISE_PROMPT.format(question=q, report=after))

        if rerun:
            flip = rng.random() < 0.5
            a, b = (after, before) if flip else (before, after)
            pw = _ask_json(judge, PAIRWISE_PROMPT.format(question=q, a=a, b=b))
            w = pw.get("winner", "tie")
            winner = "tie" if w == "tie" else ("after" if (w == "A") == flip else "before")
        else:
            winner, pw = "tie", {"reason": "reflection judged the first draft sufficient"}

        row = dict(question=q, rerun=rerun, n_drafts=len(drafts), winner=winner, judge_reason=pw.get("reason", ""),
                   before={k: s_before.get(k) for k in CRITERIA}, after={k: s_after.get(k) for k in CRITERIA},
                   sec_first_draft=round(t_first, 1), sec_total=round(t_total, 1),
                   len_before=len(before), len_after=len(after))
        rows.append(row)
        print(f"   rerun={rerun} winner={winner} before={row['before']} after={row['after']}")
        with open(RESULTS / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        time.sleep(args.sleep)

    write_summary(rows)


def write_summary(rows):
    if not rows:
        print("결과 없음")
        return
    n = len(rows)
    reruns = [r for r in rows if r["rerun"]]
    mean = lambda xs: statistics.mean(xs) if xs else float("nan")  # noqa: E731

    def avg(which, subset):
        return {k: mean([r[which][k] for r in subset if r[which][k] is not None]) for k in CRITERIA}

    b_all, a_all = avg("before", rows), avg("after", rows)
    wins = sum(r["winner"] == "after" for r in reruns)
    losses = sum(r["winner"] == "before" for r in reruns)
    ties = len(reruns) - wins - losses
    overhead = mean([r["sec_total"] - r["sec_first_draft"] for r in rows])
    first = mean([r["sec_first_draft"] for r in rows])

    lines = [
        f"## 리플렉션 전/후 비교 (질문 {n}개, judge: LLM-as-judge)",
        "",
        "| 항목 (1~5점) | 리플렉션 전 | 리플렉션 후 | 차이 |",
        "|:---|:---:|:---:|:---:|",
    ]
    for k in CRITERIA:
        lines.append(f"| {k} | {b_all[k]:.2f} | {a_all[k]:.2f} | {a_all[k] - b_all[k]:+.2f} |")
    tot_b, tot_a = mean(list(b_all.values())), mean(list(a_all.values()))
    lines += [
        f"| **평균** | **{tot_b:.2f}** | **{tot_a:.2f}** | **{tot_a - tot_b:+.2f}** |",
        "",
        f"- 리플렉션이 재작업을 결정한 비율: **{len(reruns)}/{n}** ({len(reruns) / n:.0%})",
        f"- 재작업한 경우 쌍대 비교: 리플렉션 후 승 **{wins}** / 패 **{losses}** / 무 **{ties}**",
        f"- 첫 초안까지 평균 {first:.0f}초, 리플렉션으로 늘어난 시간 평균 +{overhead:.0f}초",
        "",
        "재작업하지 않은 질문은 전/후 초안이 같으므로 점수 차이가 0이다.",
        "같은 실행 안의 첫 초안과 최종 초안을 비교하므로 검색 결과 차이는 섞이지 않는다.",
    ]
    md = "\n".join(lines) + "\n"
    (RESULTS / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
