"""
Multi-Agent Career & Transformation Suite for Global Continuous Improvement (CI) Leaders.

Architecture (Hybrid Multi-Agent Pattern):
1. Orchestrator & Router (`orchestrator_node`):
   Analyzes candidate background, industry, CI maturity, and target focus to produce
   a structured Executive Calibration Brief and route to the required specialists.
2. Parallel Level-2 Specialists (`parallel_specialists_node`):
   - Specialist A: Executive Interview Strategist (STAR/CAR Q&A with quantified KPIs)
   - Specialist B: 30-60-90 Day Transformation Architect (Phased global CI roadmap)
   Both execute concurrently via ThreadPoolExecutor for ~2x speedup.
3. Maker-Checker Quality Gate (`checker_node`):
   Audits specialist outputs for executive rigor, metric specificity, and alignment.
   Triggers a targeted refinement loop if quality score < 8 (up to MAX_REVISIONS).
4. Interactive Mock Panelist (`evaluate_mock_answer`):
   Evaluates user practice answers with a structured C-suite rubric and upgraded response.
"""

from __future__ import annotations

import operator
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

load_dotenv(override=True)

GROQ_MODEL = "openai/gpt-oss-120b"
MAX_REVISIONS = 1


def resolve_groq_api_key(explicit_key: str | None = None) -> str:
    """Resolve GROQ_API_KEY from explicit arg, env var, or Streamlit secrets."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def get_groq_llm(
    api_key: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2600,
    reasoning_effort: str = "low",
) -> ChatGroq:
    """Return a configured ChatGroq client for openai/gpt-oss-120b."""
    key = resolve_groq_api_key(api_key)
    if not key:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to .env, .streamlit/secrets.toml, or Streamlit Cloud Secrets."
        )
    return ChatGroq(
        model=GROQ_MODEL,
        api_key=key,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        max_retries=6,
    )


# ---------------------------------------------------------------------------
# Structured Output Schemas (enforced via Groq json_schema)
# ---------------------------------------------------------------------------


class CalibrationBrief(BaseModel):
    target_archetype: str = Field(
        description="Concise label for the role archetype, e.g. 'Global Multi-Site Manufacturing OpEx Turnaround'"
    )
    top_pain_points: list[str] = Field(
        description="3 to 4 core operational pain points this organization likely faces"
    )
    north_star_kpis: list[str] = Field(
        description="4 to 5 quantified KPIs a Global CI Leader should own (e.g., OEE, COPQ, Lead Time, EBITDA)"
    )
    key_stakeholders: list[str] = Field(
        description="4 to 5 critical executive and site stakeholders to align"
    )
    interview_focus_themes: list[str] = Field(
        description="3 to 4 strategic themes the Interview Strategist must probe"
    )
    plan_priorities: list[str] = Field(
        description="3 to 4 transformation priorities for the 30-60-90 Day Architect"
    )


class InterviewQA(BaseModel):
    category: str = Field(
        description="Category such as 'Executive Leadership & Change', 'Lean & Six Sigma Mastery', "
        "'Hoshin Kanri & Strategy', 'Digital & AI-Enabled CI', or 'C-Suite Pushback'"
    )
    question: str = Field(description="Realistic, high-bar executive interview question")
    why_they_ask: str = Field(description="What the C-suite/hiring panel is truly testing")
    star_response: str = Field(
        description="Detailed STAR/CAR model response tailored to the candidate's background, "
        "including concrete actions and quantified business results (%, $, lead time, OEE)"
    )
    pro_tip: str = Field(description="Executive delivery tip or common pitfall to avoid")
    follow_up_probe: str = Field(description="Likely follow-up curveball question from the panel")


class InterviewPack(BaseModel):
    questions: list[InterviewQA] = Field(
        description="5 tailored, high-impact Global CI Leader interview questions with STAR responses"
    )


class PhasePlan(BaseModel):
    phase_name: str = Field(
        description="Phase title, e.g., 'Days 1-30: Gemba, Diagnostics & Alignment'"
    )
    theme: str = Field(description="One-line strategic theme for this phase")
    objectives: list[str] = Field(description="3 clear objectives for this 30-day window")
    key_actions: list[str] = Field(description="4 concrete, domain-specific actions")
    stakeholder_cadence: str = Field(
        description="Who you meet, governance rhythm, and communication cadence"
    )
    deliverables: list[str] = Field(description="3 tangible artifacts or milestones delivered")
    success_kpis: list[str] = Field(description="2 to 3 measurable exit criteria / KPIs")


class Roadmap306090(BaseModel):
    executive_summary: str = Field(
        description="2-3 sentence executive thesis for the 90-day Global CI transformation"
    )
    phases: list[PhasePlan] = Field(
        description="Exactly 3 phases covering Days 1-30, Days 31-60, and Days 61-90"
    )
    risk_mitigations: list[str] = Field(
        description="3 key transformation risks (e.g., site resistance, initiative fatigue) and mitigations"
    )


class ReviewVerdict(BaseModel):
    score: int = Field(description="Overall executive quality score from 1 to 10")
    verdict: Literal["PASS", "REVISE"] = Field(
        description="PASS if score >= 8 and metrics/rigor are strong; otherwise REVISE"
    )
    strengths: list[str] = Field(description="2 to 3 specific strengths of the generated outputs")
    gaps_or_critique: str = Field(
        description="Actionable critique for improvement if REVISE, or brief sign-off note if PASS"
    )


class MockEvaluation(BaseModel):
    score: int = Field(description="Score from 1 to 10 for executive CI leadership readiness")
    executive_presence: str = Field(
        description="Assessment of clarity, strategic framing, and C-suite tone"
    )
    metric_rigor: str = Field(
        description="Assessment of quantified impact, root-cause depth, and sustainability"
    )
    what_worked: list[str] = Field(description="2 to 3 strengths in the candidate's answer")
    improvements: list[str] = Field(description="2 to 3 specific gaps to fix")
    upgraded_answer: str = Field(
        description="Rewritten 10/10 executive STAR response preserving the candidate's context"
    )


# ---------------------------------------------------------------------------
# LangGraph State & Nodes
# ---------------------------------------------------------------------------


class CIPrepState(TypedDict):
    api_key: str
    profile: dict[str, Any]
    mode: Literal["full", "interview_only", "plan_only"]
    brief: dict[str, Any]
    interview_pack: dict[str, Any]
    roadmap: dict[str, Any]
    review: dict[str, Any]
    revision_round: int
    trace_log: Annotated[list[dict[str, Any]], operator.add]


def _format_profile_text(profile: dict[str, Any]) -> str:
    return (
        f"Industry / Vertical: {profile.get('industry', 'Global Manufacturing & Supply Chain')}\n"
        f"Company Scale & Footprint: {profile.get('company_scale', 'Multi-site Global Enterprise (10+ sites)')}\n"
        f"Current CI Maturity: {profile.get('ci_maturity', 'Intermediate (Siloed Lean/Six Sigma pockets)')}\n"
        f"Candidate Background: {profile.get('candidate_background', 'Master Black Belt / Regional CI Lead')}\n"
        f"Primary Mandate / Pain Points: {profile.get('primary_mandate', 'Margin expansion, lead-time reduction, digital CI')}\n"
        f"Additional Context: {profile.get('custom_context', 'None provided')}"
    )


def _invoke_structured(
    llm: ChatGroq,
    schema_cls: type[BaseModel],
    system_prompt: str,
    human_prompt: str,
) -> BaseModel:
    """Invoke ChatGroq with json_mode + Pydantic validation and 1 automatic retry."""
    schema_fields = ", ".join(schema_cls.model_fields.keys())
    full_system = (
        f"{system_prompt}\n\n"
        f"IMPORTANT: Respond ONLY with a valid JSON object (no markdown fences, no schema definition) "
        f"containing these exact top-level keys: {schema_fields}."
    )
    structured = llm.with_structured_output(schema_cls, method="json_mode")
    last_err: Exception | None = None
    messages = [SystemMessage(content=full_system), HumanMessage(content=human_prompt)]
    for attempt in range(2):
        try:
            return structured.invoke(messages)
        except Exception as exc:
            last_err = exc
            if attempt == 0:
                messages.append(
                    HumanMessage(
                        content=(
                            f"Your previous JSON output failed validation: {str(exc)[:300]}. "
                            f"Return ONLY a valid JSON instance (not a JSON schema) with keys: {schema_fields}."
                        )
                    )
                )
    raise last_err  # type: ignore[misc]


def orchestrator_node(state: CIPrepState) -> dict[str, Any]:
    """Orchestrator / Router: builds the Executive Calibration Brief."""
    t0 = time.perf_counter()
    llm = get_groq_llm(state.get("api_key"), temperature=0.1, max_tokens=1600)

    system_content = (
        "You are the Chief Transformation Officer & Executive Career Orchestrator for "
        "Global Continuous Improvement (CI) Leaders. Analyze the candidate and target role "
        "profile, then produce a sharp, realistic Executive Calibration Brief that will guide "
        "downstream specialist agents."
    )
    human_content = (
        "Create an Executive Calibration Brief for this Global CI Leader candidate:\n\n"
        + _format_profile_text(state["profile"])
    )
    brief: CalibrationBrief = _invoke_structured(  # type: ignore[assignment]
        llm, CalibrationBrief, system_content, human_content
    )
    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "brief": brief.model_dump(),
        "trace_log": [
            {
                "agent": "Orchestrator & Profiler",
                "pattern": "Orchestrator / Router",
                "duration_s": elapsed,
                "status": "Completed",
                "summary": f"Calibrated archetype '{brief.target_archetype}' with {len(brief.north_star_kpis)} North Star KPIs.",
            }
        ],
    }


def _run_interview_strategist(
    api_key: str,
    profile_text: str,
    brief_dict: dict[str, Any],
    critique: str = "",
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    llm = get_groq_llm(api_key, temperature=0.25, max_tokens=3400)

    critique_block = (
        f"\n\nMAKER-CHECKER CRITIQUE TO ADDRESS IN THIS REVISION:\n{critique}"
        if critique
        else ""
    )

    system_content = (
        "You are an Executive Interview Strategist specializing in VP / Global Head of "
        "Continuous Improvement & Operational Excellence roles. Generate 5 high-bar interview "
        "questions spanning: (1) Executive Leadership & Change Management, (2) Lean / Six Sigma "
        "Technical Mastery, (3) Hoshin Kanri & Multi-Site Governance, (4) Digital / AI-Enabled CI, "
        "and (5) C-Suite Pushback / Boardroom Curveball. "
        "Every STAR response must be concrete, realistic, and include quantified business outcomes "
        "(e.g., OEE %, COPQ $, lead time, working capital, EBITDA). "
        "Return a JSON object with key 'questions', a list of 5 objects each having: "
        "category, question, why_they_ask, star_response, pro_tip, follow_up_probe."
    )
    human_content = (
        f"CANDIDATE PROFILE:\n{profile_text}\n\n"
        f"CALIBRATION BRIEF:\n{brief_dict}{critique_block}"
    )
    pack: InterviewPack = _invoke_structured(  # type: ignore[assignment]
        llm, InterviewPack, system_content, human_content
    )
    return pack.model_dump(), round(time.perf_counter() - t0, 2)


def _run_roadmap_architect(
    api_key: str,
    profile_text: str,
    brief_dict: dict[str, Any],
    critique: str = "",
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    llm = get_groq_llm(api_key, temperature=0.2, max_tokens=3200)

    critique_block = (
        f"\n\nMAKER-CHECKER CRITIQUE TO ADDRESS IN THIS REVISION:\n{critique}"
        if critique
        else ""
    )

    system_content = (
        "You are a 30-60-90 Day Global Transformation Architect for Continuous Improvement Leaders. "
        "Design an actionable, non-generic 30-60-90 day plan tailored to the candidate's industry "
        "and CI maturity. Ensure clear progression: Days 1-30 (Gemba, Value Stream Diagnostics & "
        "Stakeholder Alignment), Days 31-60 (Pilot Kaizen Waves, Governance Cadence & Quick Wins), "
        "Days 61-90 (Hoshin Kanri Deployment, Global Scaling & CFO-Validated ROI Scorecard). "
        "Return a JSON object with keys: executive_summary (string), phases (list of 3 objects, each "
        "with phase_name, theme, objectives, key_actions, stakeholder_cadence, deliverables, success_kpis), "
        "and risk_mitigations (list of 3 strings)."
    )
    human_content = (
        f"CANDIDATE PROFILE:\n{profile_text}\n\n"
        f"CALIBRATION BRIEF:\n{brief_dict}{critique_block}"
    )
    roadmap: Roadmap306090 = _invoke_structured(  # type: ignore[assignment]
        llm, Roadmap306090, system_content, human_content
    )
    return roadmap.model_dump(), round(time.perf_counter() - t0, 2)


def parallel_specialists_node(state: CIPrepState) -> dict[str, Any]:
    """Level-2 Specialist Workers running in parallel via ThreadPoolExecutor."""
    mode = state.get("mode", "full")
    api_key = state.get("api_key", "")
    profile_text = _format_profile_text(state["profile"])
    brief_dict = state["brief"]
    critique = state.get("review", {}).get("gaps_or_critique", "") if state.get("revision_round", 0) > 0 else ""

    run_interview = mode in ("full", "interview_only")
    run_plan = mode in ("full", "plan_only")

    t_wall_start = time.perf_counter()
    new_interview = state.get("interview_pack", {})
    new_roadmap = state.get("roadmap", {})
    traces: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_interview = (
            pool.submit(_run_interview_strategist, api_key, profile_text, brief_dict, critique)
            if run_interview
            else None
        )
        fut_plan = (
            pool.submit(_run_roadmap_architect, api_key, profile_text, brief_dict, critique)
            if run_plan
            else None
        )

        if fut_interview is not None:
            new_interview, dur_i = fut_interview.result()
            traces.append(
                {
                    "agent": "Interview Strategist",
                    "pattern": "Parallel Specialist (Level 2)",
                    "duration_s": dur_i,
                    "status": "Revised" if critique else "Completed",
                    "summary": f"Generated {len(new_interview.get('questions', []))} executive STAR Q&As.",
                }
            )
        if fut_plan is not None:
            new_roadmap, dur_p = fut_plan.result()
            traces.append(
                {
                    "agent": "30-60-90 Day Architect",
                    "pattern": "Parallel Specialist (Level 2)",
                    "duration_s": dur_p,
                    "status": "Revised" if critique else "Completed",
                    "summary": f"Built {len(new_roadmap.get('phases', []))}-phase transformation blueprint.",
                }
            )

    wall_s = round(time.perf_counter() - t_wall_start, 2)
    if run_interview and run_plan:
        traces.append(
            {
                "agent": "Parallel Coordinator",
                "pattern": "Parallel Execution Benefit",
                "duration_s": wall_s,
                "status": "Synced",
                "summary": f"Both specialists finished in {wall_s}s wall-clock time via concurrent execution.",
            }
        )

    return {
        "interview_pack": new_interview,
        "roadmap": new_roadmap,
        "trace_log": traces,
    }


def checker_node(state: CIPrepState) -> dict[str, Any]:
    """Maker-Checker Quality Gate: evaluates executive rigor & metric specificity."""
    t0 = time.perf_counter()
    llm = get_groq_llm(state.get("api_key"), temperature=0.0, max_tokens=1200)

    system_content = (
        "You are an Executive Bar Reviewer (CHRO + COO) auditing preparation materials for a "
        "Global Continuous Improvement Leader. Score 1-10 based on: (1) Metric specificity "
        "(concrete OEE, COPQ, lead time, EBITDA numbers), (2) Multi-site / global change-management "
        "depth, and (3) Alignment with the candidate's industry and CI maturity. "
        "Set verdict='PASS' if score >= 8, otherwise 'REVISE' with specific gaps. "
        "Return JSON with keys: score (int 1-10), verdict ('PASS' or 'REVISE'), strengths (list of strings), gaps_or_critique (string)."
    )
    human_content = (
        f"TARGET ARCHETYPE: {state.get('brief', {}).get('target_archetype')}\n\n"
        f"INTERVIEW PACK SUMMARY: {len(state.get('interview_pack', {}).get('questions', []))} questions\n"
        f"{str(state.get('interview_pack', {}))[:3500]}\n\n"
        f"30-60-90 ROADMAP SUMMARY:\n{str(state.get('roadmap', {}))[:3500]}"
    )
    verdict: ReviewVerdict = _invoke_structured(  # type: ignore[assignment]
        llm, ReviewVerdict, system_content, human_content
    )
    elapsed = round(time.perf_counter() - t0, 2)

    current_round = state.get("revision_round", 0)
    will_revise = verdict.verdict == "REVISE" and current_round < MAX_REVISIONS

    return {
        "review": verdict.model_dump(),
        "revision_round": current_round + (1 if will_revise else 0),
        "trace_log": [
            {
                "agent": "Executive Bar Reviewer",
                "pattern": "Maker-Checker / Reflection Gate",
                "duration_s": elapsed,
                "status": "Triggering Revision" if will_revise else verdict.verdict,
                "summary": f"Score: {verdict.score}/10 ({verdict.verdict}). {verdict.gaps_or_critique}",
            }
        ],
    }


def route_after_checker(state: CIPrepState) -> str:
    review = state.get("review", {})
    if review.get("verdict") == "REVISE" and state.get("revision_round", 0) <= MAX_REVISIONS:
        # Note: checker_node already incremented revision_round if it decided to revise.
        # Check status in last trace or revision_round <= MAX_REVISIONS.
        last_trace = state.get("trace_log", [])[-1] if state.get("trace_log") else {}
        if last_trace.get("status") == "Triggering Revision":
            return "revise"
    return "done"


def build_ci_graph():
    """Compile the Hybrid Multi-Agent LangGraph."""
    builder = StateGraph(CIPrepState)
    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("specialists", parallel_specialists_node)
    builder.add_node("checker", checker_node)

    builder.add_edge(START, "orchestrator")
    builder.add_edge("orchestrator", "specialists")
    builder.add_edge("specialists", "checker")
    builder.add_conditional_edges(
        "checker",
        route_after_checker,
        {"revise": "specialists", "done": END},
    )
    return builder.compile()


def evaluate_mock_answer(
    api_key: str,
    profile: dict[str, Any],
    question: str,
    user_answer: str,
) -> dict[str, Any]:
    """Mock Executive Panelist: grades a user's practice answer and provides an upgraded version."""
    llm = get_groq_llm(api_key, temperature=0.2, max_tokens=2000)

    system_content = (
        "You are a tough C-Suite Interview Panelist evaluating a candidate for a Global "
        "Continuous Improvement Leader role. Grade their answer honestly on executive presence, "
        "Lean/Six Sigma depth, and quantified financial/operational impact. Then provide an "
        "upgraded 10/10 STAR response they can use. "
        "Return JSON with keys: score (int 1-10), executive_presence (string), metric_rigor (string), "
        "what_worked (list of strings), improvements (list of strings), upgraded_answer (string)."
    )
    human_content = (
        f"CANDIDATE PROFILE:\n{_format_profile_text(profile)}\n\n"
        f"INTERVIEW QUESTION:\n{question}\n\n"
        f"CANDIDATE'S DRAFT ANSWER:\n{user_answer}"
    )
    res: MockEvaluation = _invoke_structured(  # type: ignore[assignment]
        llm, MockEvaluation, system_content, human_content
    )
    return res.model_dump()
