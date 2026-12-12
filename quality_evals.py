"""DeepEval quality evaluations for a generated playbook."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import telemetry

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

# name -> (threshold, what it measures, how to improve it)
METRICS: dict[str, tuple[float, str, str]] = {
    "STAR structure": (
        1.0,
        "Code check: share of answers that have all four STAR headings.",
        "Ask for STAR as four separate schema fields instead of one string, so validation enforces them.",
    ),
    "Answer relevancy": (
        0.7,
        "DeepEval AnswerRelevancy: share of statements in an answer that address its question.",
        "Tell the Interview Strategist to open Action with the exact challenge asked, and cut generic background.",
    ),
    "Metric specificity": (
        0.7,
        "DeepEval G-Eval: results are quantified with baselines, deltas and time frames.",
        "Require 'from X to Y in N months' in every Result bullet and give the agent the candidate's real figures.",
    ),
    "Profile alignment": (
        0.7,
        "DeepEval G-Eval: content fits the industry, scale, maturity and mandate.",
        "Add a richer profile (resume, job description) and retrieve industry examples (RAG) for the agents.",
    ),
    "Plan actionability": (
        0.7,
        "DeepEval G-Eval: 30-60-90 actions have owners, cadence, deliverables and measurable exits.",
        "Add owner and due-week fields to the phase schema and reject phases without measurable exit criteria.",
    ),
}


def star_structure_score(questions: list[dict[str, Any]]) -> float:
    if not questions:
        return 0.0
    good = sum(
        all(re.search(rf"\b{part}s?\b\**\s*:", str(q.get("star_response", ""))) for part in ("Situation", "Task", "Action", "Result"))
        for q in questions
    )
    return good / len(questions)


def _row(name: str, score: float | None, reason: str) -> dict[str, Any]:
    threshold = METRICS[name][0]
    return {
        "metric": name,
        "score": None if score is None else round(float(score), 3),
        "threshold": threshold,
        "passed": score is not None and score >= threshold,
        "reason": reason,
    }


def evaluate_playbook(state: dict[str, Any], api_key: str, max_answers: int = 3) -> dict[str, Any]:
    """Score one playbook. A metric that errors is reported as not scored, not as a fail."""
    from deepeval.metrics import AnswerRelevancyMetric, GEval
    from deepeval.models import GPTModel
    from deepeval.test_case import LLMTestCase, SingleTurnParams

    from ci_agents import OPENAI_MODEL

    started = time.perf_counter()
    judge = GPTModel(model=OPENAI_MODEL, api_key=api_key, temperature=0.0)
    profile = str(state.get("profile", {}))
    questions = (state.get("interview_pack") or {}).get("questions") or []
    roadmap = state.get("roadmap") or {}
    rows: list[dict[str, Any]] = []

    def geval(name: str, criteria: str, case: "LLMTestCase") -> None:
        try:
            metric = GEval(
                name=name,
                criteria=criteria,
                evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
                model=judge,
                threshold=METRICS[name][0],
                async_mode=False,
            )
            metric.measure(case, _show_indicator=False)
            rows.append(_row(name, metric.score, metric.reason or ""))
        except Exception as exc:
            rows.append(_row(name, None, f"Not scored ({type(exc).__name__})."))

    if questions:
        score = star_structure_score(questions)
        rows.append(_row("STAR structure", score, f"{round(score * len(questions))} of {len(questions)} answers complete."))

        scores, reasons = [], []
        for qa in questions[:max_answers]:
            try:
                metric = AnswerRelevancyMetric(model=judge, threshold=0.7, async_mode=False)
                metric.measure(
                    LLMTestCase(input=qa.get("question", ""), actual_output=qa.get("star_response", "")),
                    _show_indicator=False,
                )
                scores.append(metric.score)
                reasons.append(metric.reason or "")
            except Exception as exc:
                reasons.append(f"Not scored ({type(exc).__name__}).")
        mean = sum(scores) / len(scores) if scores else None
        worst = reasons[scores.index(min(scores))] if scores else reasons[0]
        rows.append(_row("Answer relevancy", mean, f"Mean of {len(scores)} answers. {worst}"))

        answers = "\n\n".join(f"Q: {q.get('question')}\n{q.get('star_response')}" for q in questions)
        geval(
            "Metric specificity",
            "Do the answers quantify results with concrete figures, baselines and time frames, "
            "without vague claims such as 'significantly improved'?",
            LLMTestCase(input=profile, actual_output=answers),
        )

    content = f"{state.get('interview_pack', {})}\n{roadmap}"
    geval(
        "Profile alignment",
        "Is the material tailored to the industry, company scale, CI maturity, background and mandate "
        "in the input, rather than generic advice?",
        LLMTestCase(input=profile, actual_output=content),
    )
    if roadmap.get("phases"):
        geval(
            "Plan actionability",
            "Does each phase give concrete actions, stakeholder cadence, deliverables and measurable exit "
            "criteria that build on the previous phase?",
            LLMTestCase(input=profile, actual_output=str(roadmap)),
        )

    scored = [r for r in rows if r["score"] is not None]
    summary = {
        "metrics": rows,
        "overall": round(sum(r["score"] for r in scored) / len(scored), 3) if scored else None,
        "pass_rate": round(sum(r["passed"] for r in scored) / len(scored), 3) if scored else None,
        "seconds": round(time.perf_counter() - started, 1),
        "model": OPENAI_MODEL,
    }
    # Reasons can quote generated text, so only scores are persisted.
    telemetry.record(
        "eval",
        overall=summary["overall"],
        pass_rate=summary["pass_rate"],
        seconds=summary["seconds"],
        scores={r["metric"]: r["score"] for r in rows},
    )
    return summary
