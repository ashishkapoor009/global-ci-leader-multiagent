"""The "Guardrails & Evals" and "Observability" tabs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

import telemetry
from quality_evals import METRICS

ABOUT_GUARDRAILS = """
**NVIDIA NeMo Guardrails** is an open-source toolkit that puts programmable checks ("rails") around a
language model. Instead of hoping the prompt keeps the model in line, each message is checked before the
model sees it and before the user sees the answer.

| Rail type | When it runs | Used here |
|---|---|---|
| **Input** | On what the user typed | ✅ Profile fields and practice answers |
| **Output** | On what the model wrote | ✅ Interview pack and 30-60-90 plan |
| Dialog | Steers conversation flow | — (this app is not a chatbot) |
| Retrieval | On retrieved documents | — (no RAG yet) |
| Execution | On tool calls | — |

**Files:** `rails/config.yml` lists the active rails and the policy prompts, `rails/rails.co` defines the
flows in Colang (NeMo's rule language), and `safety.py` registers the Python actions.

**Rails active in this app**
1. `check prompt injection` (code): attempts to override or reveal instructions.
2. `check sensitive input` (code): API keys, private keys, card numbers, US social security numbers.
3. `self check input` (model): off-topic, abusive or deceptive requests.
4. `check sensitive output` (code): the same sensitive data in generated text.
5. `self check output` (model): discrimination, unlawful or deceptive advice, leaked instructions.

**What happens on a block:** blocked input stops the run before any agent is called. Blocked output is
regenerated once with the reason; if still blocked, that section is withheld.
"""

SCORING = """
**NeMo Guardrails does not produce a score.** Each rail answers *pass* or *block*. The figures above are
this app's own summary of those verdicts:

- **Pass rate** = checks passed ÷ checks run.
- **Degraded** = checks where NeMo or the model was unreachable, so only the code checks ran. The text is
  then let through, so watch this number.
- A high block rate is not automatically bad or good: review whether blocks were correct.
- Pass rate does **not** measure accuracy. It cannot tell you how many unsafe texts slipped through; that
  needs a labelled red-team set (`tests/test_guardrails.py` is a starting point).

**DeepEval** scores quality from 0 to 1. A metric passes at or above its threshold. **Overall** is the plain
average of the scored metrics. The judge is the same model that writes the content, so expect some leniency.
"""

GENERAL_IMPROVEMENTS = [
    "Build a labelled set of safe and unsafe inputs, then track false blocks and misses, not only pass rate.",
    "Use a different, stronger model as the DeepEval judge to reduce self-grading bias.",
    "Add a hallucination/faithfulness rail and metric once the candidate's resume or job description is supplied as context.",
    "Add a dedicated jailbreak or content-safety classifier for input, which catches rephrasings that patterns miss.",
    "Widen sensitive-data detection (for example with Presidio) to cover phone numbers, addresses and national IDs.",
    "Run the eval suite on every prompt or model change and fail the change if scores drop.",
]


def _when(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%d %b %H:%M:%S")


def render_quality_tab(result: dict[str, Any] | None, evals: dict[str, Any] | None, on_evaluate=None) -> None:
    st.subheader("🛡️ NeMo Guardrails performance")
    events = telemetry.load("guardrail")
    if events:
        total = len(events)
        blocked = sum(not e.get("allowed") for e in events)
        degraded = sum(bool(e.get("degraded")) for e in events)
        cols = st.columns(4)
        cols[0].metric("Checks run", total)
        cols[1].metric("Pass rate", f"{(total - blocked) / total:.0%}")
        cols[2].metric("Blocked", blocked)
        cols[3].metric("Degraded", degraded)
        frame = pd.DataFrame(events)
        frame["verdict"] = frame["allowed"].map({True: "passed", False: "blocked"})
        st.bar_chart(frame.groupby(["stage", "verdict"]).size().unstack(fill_value=0))
    else:
        st.info("No guardrail checks recorded yet. Run the studio to see them here.")

    if result and result.get("guardrails"):
        st.markdown("**This run**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Stage": g["stage"],
                        "Checked": g["target"],
                        "Verdict": "✅ Passed" if g["allowed"] else "⛔ Blocked",
                        "Rail": g.get("rail") or "—",
                        "Engine": g["engine"],
                        "Seconds": g.get("seconds"),
                    }
                    for g in result["guardrails"]
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()
    st.subheader("🧪 DeepEval quality scores")
    if result and not result.get("blocked") and on_evaluate:
        if st.button("Run evaluations on this playbook"):
            with st.spinner("DeepEval is scoring the playbook (about a minute)..."):
                on_evaluate()
            st.rerun()

    if evals and evals.get("metrics"):
        cols = st.columns(3)
        cols[0].metric("Overall", "—" if evals["overall"] is None else f"{evals['overall']:.2f}")
        cols[1].metric("Metrics passing", "—" if evals["pass_rate"] is None else f"{evals['pass_rate']:.0%}")
        cols[2].metric("Eval time", f"{evals['seconds']}s")
        for row in evals["metrics"]:
            score = row["score"]
            icon = "⚪" if score is None else "✅" if row["passed"] else "❌"
            shown = "not scored" if score is None else f"{score:.2f}"
            st.progress(
                min(max(score or 0.0, 0.0), 1.0),
                text=f"{icon} {row['metric']}: {shown} (pass ≥ {row['threshold']:.2f})",
            )
            st.caption(f"{METRICS[row['metric']][1]} {row['reason']}")
    else:
        st.info("No evaluation for this run yet.")

    history = [e for e in telemetry.load("eval") if e.get("overall") is not None]
    if len(history) > 1:
        st.markdown("**Score trend**")
        st.line_chart(pd.DataFrame([{"run": i + 1, **e["scores"]} for i, e in enumerate(history[-30:])]).set_index("run"))

    st.divider()
    st.subheader("📖 What are NeMo Guardrails?")
    st.markdown(ABOUT_GUARDRAILS)
    st.subheader("🧮 How this is currently scored")
    st.markdown(SCORING)

    st.subheader("🚀 How to improve further")
    failing = [r for r in (evals or {}).get("metrics", []) if r["score"] is not None and not r["passed"]]
    if failing:
        st.markdown("**From this run's failing metrics**")
        for row in failing:
            st.warning(f"**{row['metric']}** ({row['score']:.2f}): {METRICS[row['metric']][2]}")
    if any(e.get("degraded") for e in events):
        st.warning("Some guardrail checks were degraded. Check the OpenAI key, quota and model access.")
    st.markdown("**Next steps**")
    for item in GENERAL_IMPROVEMENTS:
        st.markdown(f"- {item}")


def render_observability_tab() -> None:
    st.subheader("📈 Observability")
    st.caption(
        "Covers all sessions since the app last restarted. Metadata only; no typed text is stored. "
        "Tokens and cost cover agent calls, not the guardrail or DeepEval judge calls."
    )
    calls = telemetry.load("llm_call")
    heals = telemetry.load("heal")
    if not calls:
        st.info("No model calls recorded yet.")
    else:
        frame = pd.DataFrame(calls)
        for column in ("error", "cost"):
            if column not in frame:
                frame[column] = None
        cost = pd.to_numeric(frame["cost"], errors="coerce").sum()
        cols = st.columns(5)
        cols[0].metric("Model calls", len(frame))
        cols[1].metric("Error rate", f"{frame['error'].notna().mean():.0%}")
        cols[2].metric("p95 latency", f"{frame['seconds'].quantile(0.95):.1f}s")
        cols[3].metric("Tokens", f"{int(frame['input_tokens'].sum() + frame['output_tokens'].sum()):,}")
        cols[4].metric("Est. cost", f"${cost:.3f}")

        by_agent = frame.groupby("agent").agg(
            calls=("seconds", "size"),
            avg_seconds=("seconds", "mean"),
            input_tokens=("input_tokens", "sum"),
            output_tokens=("output_tokens", "sum"),
            errors=("error", "count"),
        )
        left, right = st.columns(2)
        left.markdown("**Average latency by output (s)**")
        left.bar_chart(by_agent["avg_seconds"])
        right.markdown("**Tokens by output**")
        right.bar_chart(by_agent[["input_tokens", "output_tokens"]])
        st.dataframe(by_agent.round(2), use_container_width=True)

        st.markdown("**Recent calls**")
        recent = frame.tail(20).iloc[::-1].copy()
        recent["time"] = recent["ts"].map(_when)
        st.dataframe(
            recent[["time", "agent", "model", "seconds", "input_tokens", "output_tokens", "error"]],
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("**🔁 Self-healing events**")
    if heals:
        frame = pd.DataFrame(heals[-30:]).iloc[::-1]
        frame["time"] = frame["ts"].map(_when)
        st.dataframe(frame[["time", "agent", "action", "recovered"]], hide_index=True, use_container_width=True)
    else:
        st.success("No recoveries needed so far.")
