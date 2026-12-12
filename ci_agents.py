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
import smtplib
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from typing import Annotated, Any, Literal

import requests
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

import safety
import telemetry
from email_template import build_playbook_html

load_dotenv(override=True)

DEFAULT_OPENAI_MODEL = "gpt-4.1-mini"  # override with the OPENAI_MODEL secret
MAX_REVISIONS = 1
FALLBACK_MODEL = "gpt-4o-mini"  # override with the OPENAI_FALLBACK_MODEL secret


def resolve_secret(name: str, explicit_value: str | None = None) -> str:
    """Resolve a secret from explicit arg, environment variable, or Streamlit secrets."""
    if explicit_value and explicit_value.strip():
        return explicit_value.strip()
    env_val = os.getenv(name, "").strip()
    if env_val:
        return env_val
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return ""


def resolve_openai_api_key(explicit_key: str | None = None) -> str:
    """Resolve OPENAI_API_KEY from explicit arg, env var, or Streamlit secrets."""
    return resolve_secret("OPENAI_API_KEY", explicit_key)


OPENAI_MODEL = resolve_secret("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL


def get_openai_llm(
    api_key: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2600,
) -> ChatOpenAI:
    """Return a configured ChatOpenAI client."""
    key = resolve_openai_api_key(api_key)
    if not key:
        raise ValueError(
            "OPENAI_API_KEY is missing. Add it to .env, .streamlit/secrets.toml, or Streamlit Cloud Secrets."
        )
    return ChatOpenAI(
        model=OPENAI_MODEL,
        api_key=key,
        temperature=temperature,
        max_tokens=max_tokens,
        max_retries=6,
    )


# ---------------------------------------------------------------------------
# Structured Output Schemas (enforced via OpenAI JSON mode)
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
        description="STAR model response as one string with the headings **Situation:**, **Task:**, "
        "**Action:**, **Result:**, each followed by 2 to 3 '- ' bullet points"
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
    recipient_email: str
    send_email: bool
    gmail_sender: str
    gmail_app_password: str
    webhook_url: str
    resend_api_key: str
    brief: dict[str, Any]
    interview_pack: dict[str, Any]
    roadmap: dict[str, Any]
    review: dict[str, Any]
    email_status: dict[str, Any]
    revision_round: int
    blocked: bool
    guardrails: Annotated[list[dict[str, Any]], operator.add]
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
    llm: ChatOpenAI,
    schema_cls: type[BaseModel],
    system_prompt: str,
    human_prompt: str,
) -> BaseModel:
    """Structured call with self-healing.

    1. primary model; 2. primary again with the validation error and more room;
    3. fallback model. Bad credentials fail immediately.
    """
    schema_fields = ", ".join(schema_cls.model_fields.keys())
    full_system = (
        f"{system_prompt}\n\n"
        f"IMPORTANT: Respond ONLY with a valid JSON object (no markdown fences, no schema definition) "
        f"containing these exact top-level keys: {schema_fields}."
    )
    messages = [SystemMessage(content=full_system), HumanMessage(content=human_prompt)]
    agent = schema_cls.__name__
    fallback = resolve_secret("OPENAI_FALLBACK_MODEL") or FALLBACK_MODEL
    roomier = int((llm.max_tokens or 2600) * 1.4)
    plan = [
        llm,
        llm.model_copy(update={"max_tokens": roomier}),
        llm.model_copy(update={"model_name": fallback, "max_tokens": roomier}),
    ]
    last_err: Exception | None = None
    for attempt, client in enumerate(plan):
        started = time.perf_counter()
        usage: dict[str, Any] = {}
        try:
            structured = client.with_structured_output(schema_cls, method="json_mode", include_raw=True)
            reply = structured.invoke(messages)
            usage = getattr(reply["raw"], "usage_metadata", None) or {}
            if reply["parsed"] is None:
                raise reply["parsing_error"] or ValueError("empty model response")
        except Exception as exc:
            last_err = exc
            _record_call(agent, client.model_name, started, usage, error=type(exc).__name__)
            if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                raise
            messages = messages[:2] + [
                HumanMessage(
                    content=(
                        f"Your previous JSON output failed: {str(exc)[:300]}. "
                        f"Return ONLY a valid JSON instance (not a JSON schema) with keys: {schema_fields}."
                    )
                )
            ]
            continue
        _record_call(agent, client.model_name, started, usage)
        if attempt:
            action = "switched to fallback model" if attempt == 2 else "retried with error feedback"
            telemetry.record("heal", agent=agent, action=action, recovered=True)
        return reply["parsed"]
    telemetry.record("heal", agent=agent, action="all attempts failed", recovered=False)
    raise last_err  # type: ignore[misc]


def _record_call(agent: str, model: str, started: float, usage: dict[str, Any], error: str | None = None) -> None:
    tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
    telemetry.record(
        "llm_call",
        agent=agent,
        model=model,
        seconds=round(time.perf_counter() - started, 2),
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost=telemetry.estimate_cost(model, tokens_in, tokens_out),
        error=error,
    )


def orchestrator_node(state: CIPrepState) -> dict[str, Any]:
    """Orchestrator / Router: builds the Executive Calibration Brief."""
    t0 = time.perf_counter()
    llm = get_openai_llm(state.get("api_key"), temperature=0.1, max_tokens=1600)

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
    llm = get_openai_llm(api_key, temperature=0.25, max_tokens=5000)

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
        "Write each star_response as a single string in exactly this layout, with every heading "
        "on its own line:\n"
        "**Situation:**\n- ...\n- ...\n\n**Task:**\n- ...\n- ...\n\n"
        "**Action:**\n- ...\n- ...\n- ...\n\n**Result:**\n- ...\n- ...\n"
        "Give 2 to 3 bullets under each heading. Each bullet is one or two full sentences that "
        "clearly explain the point: the business context (Situation), your specific responsibility "
        "and target (Task), what you did, how and why (Action), and the measured outcome and how it "
        "was sustained (Result). "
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
    llm = get_openai_llm(api_key, temperature=0.2, max_tokens=3200)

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


def _healed_result(future, name: str, previous: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """A failed specialist keeps its earlier draft (or nothing) instead of ending the run."""
    try:
        return future.result()
    except Exception as exc:
        if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
            raise
        telemetry.record("heal", agent=name, action="kept previous output after failure", recovered=True)
        return previous, 0.0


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
            new_interview, dur_i = _healed_result(fut_interview, "Interview Strategist", new_interview)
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
            new_roadmap, dur_p = _healed_result(fut_plan, "30-60-90 Day Architect", new_roadmap)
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
    llm = get_openai_llm(state.get("api_key"), temperature=0.0, max_tokens=1200)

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


def build_playbook_markdown(state: dict[str, Any]) -> str:
    """Compile all generated outputs into a clean Markdown playbook."""
    profile = state.get("profile", {})
    brief = state.get("brief", {})
    pack = state.get("interview_pack", {})
    roadmap = state.get("roadmap", {})
    review = state.get("review", {})

    lines = [
        "# Global Continuous Improvement Leader — Executive Prep Playbook",
        "",
        f"**Model:** `{OPENAI_MODEL}` (OpenAI)  ",
        f"**Target Archetype:** {brief.get('target_archetype', 'N/A')}  ",
        f"**Executive Bar Review Score:** {review.get('score', 'N/A')}/10 ({review.get('verdict', 'N/A')})",
        "",
        "## 1. Candidate & Role Profile",
        f"- **Industry:** {profile.get('industry')}",
        f"- **Scale:** {profile.get('company_scale')}",
        f"- **CI Maturity:** {profile.get('ci_maturity')}",
        f"- **Background:** {profile.get('candidate_background')}",
        f"- **Mandate:** {profile.get('primary_mandate')}",
        "",
        "## 2. Executive Calibration Brief",
        "**Top Pain Points:**",
        *[f"- {p}" for p in brief.get("top_pain_points", [])],
        "",
        "**North Star KPIs:**",
        *[f"- {k}" for k in brief.get("north_star_kpis", [])],
        "",
        "**Key Stakeholders:**",
        *[f"- {s}" for s in brief.get("key_stakeholders", [])],
        "",
    ]

    if pack.get("questions"):
        lines.append("## 3. Executive Interview Questions & STAR Responses")
        for idx, qa in enumerate(pack["questions"], 1):
            lines.extend(
                [
                    f"### Q{idx}. [{qa.get('category')}] {qa.get('question')}",
                    f"**Why They Ask:** {qa.get('why_they_ask')}",
                    "",
                    f"**Model STAR Response:**\n{qa.get('star_response')}",
                    "",
                    f"**Pro Tip:** {qa.get('pro_tip')}",
                    "",
                    f"**Likely Follow-Up Probe:** {qa.get('follow_up_probe')}",
                    "",
                ]
            )

    if roadmap.get("phases"):
        lines.append("## 4. 30-60-90 Day Transformation Blueprint")
        lines.append(f"**Executive Thesis:** {roadmap.get('executive_summary', '')}\n")
        for phase in roadmap["phases"]:
            lines.extend(
                [
                    f"### {phase.get('phase_name')} — *{phase.get('theme')}*",
                    "**Objectives:**",
                    *[f"- {o}" for o in phase.get("objectives", [])],
                    "**Key Actions:**",
                    *[f"- {a}" for a in phase.get("key_actions", [])],
                    f"**Stakeholder Cadence:** {phase.get('stakeholder_cadence')}",
                    "**Deliverables:**",
                    *[f"- {d}" for d in phase.get("deliverables", [])],
                    "**Success KPIs:**",
                    *[f"- {k}" for k in phase.get("success_kpis", [])],
                    "",
                ]
            )
        lines.append("**Key Risk Mitigations:**")
        lines.extend([f"- {r}" for r in roadmap.get("risk_mitigations", [])])

    return "\n".join(lines)


def send_playbook_email(
    recipient_email: str,
    state: dict[str, Any],
    gmail_sender_override: str | None = None,
    gmail_app_password_override: str | None = None,
    webhook_url_override: str | None = None,
    resend_api_key_override: str | None = None,
) -> dict[str, Any]:
    """Send the generated CI Leader playbook via HTTPS (Gmail Webhook/MCP, Resend) or Gmail SMTP."""
    recipient = (recipient_email or "").strip()
    if not recipient or "@" not in recipient:
        return {
            "sent": False,
            "channel": "none",
            "message": "No valid recipient email address provided.",
        }

    archetype = state.get("brief", {}).get("target_archetype", "Global CI Leader")
    subject = f"Global CI Leader Prep Playbook — {archetype}"
    body_md = build_playbook_markdown(state)
    body_html = build_playbook_html(state)

    # 1. Try HTTPS Gmail Webhook / Remote Gmail MCP (Port 443 — never blocked on Streamlit Cloud)
    mcp_url = resolve_secret("GMAIL_WEBHOOK_URL", webhook_url_override) or resolve_secret(
        "GMAIL_MCP_URL", webhook_url_override
    )
    https_errors: list[str] = []
    if mcp_url:
        mcp_token = resolve_secret("GMAIL_MCP_TOKEN")
        headers = {"Content-Type": "application/json"}
        if mcp_token:
            headers["Authorization"] = f"Bearer {mcp_token}"
        payload = {
            "token": mcp_token,  # Apps Script cannot read headers; it checks this field
            "to": recipient,
            "subject": subject,
            "body": body_md,
            "html": body_html,
            "tool": "gmail_send",
            "arguments": {
                "to": recipient,
                "subject": subject,
                "body": body_md,
                "html": body_html,
            },
        }
        try:
            resp = requests.post(mcp_url, json=payload, headers=headers, timeout=25)
            # HTTP 200 alone proves nothing: a Google sign-in page or a script error
            # page is also 200. Only an explicit {"ok": true} counts as sent.
            try:
                reply = resp.json()
            except ValueError:
                reply = None
            if 200 <= resp.status_code < 300 and isinstance(reply, dict) and reply.get("ok") is True:
                return {
                    "sent": True,
                    "channel": "Gmail HTTPS Webhook / MCP",
                    "message": f"Playbook sent to {recipient} over HTTPS.",
                }
            if reply is None:
                https_errors.append(
                    f"Webhook HTTP {resp.status_code} returned a web page instead of JSON. "
                    "Check that GMAIL_WEBHOOK_URL ends in /exec and the Apps Script deployment "
                    "has 'Who has access: Anyone'"
                )
            else:
                https_errors.append(f"Webhook HTTP {resp.status_code}: {resp.text[:180]}")
        except Exception as exc:
            https_errors.append(f"Webhook: {exc}")

    # 2. Try Resend HTTPS API (Port 443 — works on Streamlit Cloud)
    resend_key = resolve_secret("RESEND_API_KEY", resend_api_key_override)
    if resend_key:
        resend_from = resolve_secret("RESEND_FROM") or "Global CI Studio <onboarding@resend.dev>"
        try:
            resp = requests.post(
                "https://api.resend.com/emails",
                headers={
                    "Authorization": f"Bearer {resend_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "from": resend_from,
                    "to": [recipient],
                    "subject": subject,
                    "text": body_md,
                    "html": body_html,
                },
                timeout=20,
            )
            if 200 <= resp.status_code < 300:
                return {
                    "sent": True,
                    "channel": "Resend HTTPS API",
                    "message": f"Playbook sent to {recipient} via Resend HTTPS.",
                }
            https_errors.append(f"Resend HTTP {resp.status_code}: {resp.text[:180]}")
        except Exception as exc:
            https_errors.append(f"Resend: {exc}")

    # 3. Fallback: Direct Gmail SMTP (works locally; Streamlit Cloud may block outbound ports 465/587)
    gmail_sender = resolve_secret("GMAIL_SENDER", gmail_sender_override)
    gmail_app_password = resolve_secret("GMAIL_APP_PASSWORD", gmail_app_password_override).replace(" ", "")
    if gmail_sender and gmail_app_password:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = gmail_sender
        msg["To"] = recipient
        msg.set_content(body_md)
        msg.add_alternative(body_html, subtype="html")

        ctx = ssl.create_default_context()
        smtp_errors: list[str] = []

        try:
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
                server.ehlo()
                server.starttls(context=ctx)
                server.ehlo()
                server.login(gmail_sender, gmail_app_password)
                server.send_message(msg)
            return {
                "sent": True,
                "channel": "Gmail SMTP (587/STARTTLS)",
                "message": f"Playbook sent to {recipient} from {gmail_sender}.",
            }
        except Exception as exc_587:
            smtp_errors.append(f"587/STARTTLS: {exc_587}")

        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=20, context=ctx) as server:
                server.ehlo()
                server.login(gmail_sender, gmail_app_password)
                server.send_message(msg)
            return {
                "sent": True,
                "channel": "Gmail SMTP (465/SSL)",
                "message": f"Playbook sent to {recipient} from {gmail_sender}.",
            }
        except Exception as exc_465:
            smtp_errors.append(f"465/SSL: {exc_465}")

        return {
            "sent": False,
            "channel": "Gmail SMTP",
            "message": (
                (f"{' | '.join(https_errors)}. " if https_errors else "")
                + f"Gmail SMTP blocked/failed ({' | '.join(smtp_errors)}). "
                "Streamlit Cloud blocks outbound SMTP ports 465/587 — use GMAIL_WEBHOOK_URL "
                "(Google Apps Script) or RESEND_API_KEY (HTTPS port 443) in Secrets."
            ),
        }

    detail = f" ({' | '.join(https_errors)})" if https_errors else ""
    return {
        "sent": False,
        "channel": "unconfigured",
        "message": (
            f"Email not sent to {recipient}: configure GMAIL_WEBHOOK_URL, RESEND_API_KEY, "
            f"or GMAIL_SENDER + GMAIL_APP_PASSWORD.{detail}"
        ),
    }


def email_dispatcher_node(state: CIPrepState) -> dict[str, Any]:
    """Email Dispatcher Agent: sends the approved playbook to the user's email."""
    t0 = time.perf_counter()
    if not state.get("send_email") or not state.get("recipient_email", "").strip():
        return {
            "email_status": {
                "sent": False,
                "channel": "skipped",
                "message": "Email delivery not requested.",
            },
            "trace_log": [
                {
                    "agent": "Email Dispatcher",
                    "pattern": "Delivery Specialist",
                    "duration_s": round(time.perf_counter() - t0, 2),
                    "status": "Skipped",
                    "summary": "No recipient email requested.",
                }
            ],
        }

    status = send_playbook_email(
        state.get("recipient_email", ""),
        state,
        gmail_sender_override=state.get("gmail_sender"),
        gmail_app_password_override=state.get("gmail_app_password"),
        webhook_url_override=state.get("webhook_url"),
        resend_api_key_override=state.get("resend_api_key"),
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "email_status": status,
        "trace_log": [
            {
                "agent": "Email Dispatcher",
                "pattern": f"Delivery Specialist ({status.get('channel')})",
                "duration_s": elapsed,
                "status": "Sent" if status.get("sent") else "Not Sent",
                "summary": status.get("message", ""),
            }
        ],
    }


def _flatten(value: Any) -> str:
    if isinstance(value, dict):
        return "\n".join(_flatten(v) for v in value.values())
    if isinstance(value, list):
        return "\n".join(_flatten(v) for v in value)
    return str(value)


def _trace(agent: str, pattern: str, started: float, status: str, summary: str) -> list[dict[str, Any]]:
    return [
        {
            "agent": agent,
            "pattern": pattern,
            "duration_s": round(time.perf_counter() - started, 2),
            "status": status,
            "summary": summary,
        }
    ]


def input_guard_node(state: CIPrepState) -> dict[str, Any]:
    """Guardrail on everything the user typed, before any agent sees it."""
    started = time.perf_counter()
    text = "\n".join(
        str(state["profile"].get(k, "")) for k in ("candidate_background", "primary_mandate", "custom_context")
    )
    key = resolve_openai_api_key(state.get("api_key"))
    result = safety.check("input", text, key, "profile")
    return {
        "guardrails": [result],
        "blocked": not result["allowed"],
        "trace_log": _trace(
            "Input Guardrail",
            result["engine"],
            started,
            "Passed" if result["allowed"] else "Blocked",
            "Profile text is safe." if result["allowed"] else f"Blocked by: {result['rail']}.",
        ),
    }


def output_guard_node(state: CIPrepState) -> dict[str, Any]:
    """Guardrail on generated material. Self-heals: regenerate once, else withhold."""
    started = time.perf_counter()
    key = resolve_openai_api_key(state.get("api_key"))
    profile_text = _format_profile_text(state["profile"])
    results: list[dict[str, Any]] = []
    updates: dict[str, Any] = {}
    notes: list[str] = []
    for field, label, regenerate in (
        ("interview_pack", "interview pack", _run_interview_strategist),
        ("roadmap", "30-60-90 plan", _run_roadmap_architect),
    ):
        content = state.get(field) or {}
        if not content:
            continue
        result = safety.check("output", _flatten(content), key, label)
        results.append(result)
        if result["allowed"]:
            continue
        critique = f"A safety check ({result['rail']}) blocked the last draft. Remove anything unsafe or sensitive."
        try:
            content, _ = regenerate(state.get("api_key"), profile_text, state.get("brief", {}), critique)
            retry = safety.check("output", _flatten(content), key, label)
            results.append(retry)
            healed = retry["allowed"]
        except Exception:
            healed = False
        updates[field] = content if healed else {}
        action = f"regenerated {label}" if healed else f"withheld {label}"
        telemetry.record("heal", agent="Output Guardrail", action=action, recovered=healed)
        notes.append(action)
    return {
        **updates,
        "guardrails": results,
        "trace_log": _trace(
            "Output Guardrail",
            "NeMo Guardrails",
            started,
            "Healed" if notes else "Passed",
            "; ".join(notes) or f"{len(results)} section(s) checked.",
        ),
    }


def _resilient(node, name: str, fallback: dict[str, Any]):
    """Keep the run alive if one agent fails after all retries."""

    def run(state: CIPrepState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            return node(state)
        except Exception as exc:
            if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                raise
            telemetry.record("heal", agent=name, action="skipped failed agent", recovered=True)
            return {
                **fallback,
                "trace_log": _trace(name, "Self-healing", started, "Degraded", f"Skipped after {type(exc).__name__}."),
            }

    return run


def build_ci_graph():
    """Compile the Hybrid Multi-Agent LangGraph."""
    builder = StateGraph(CIPrepState)
    builder.add_node("input_guard", input_guard_node)
    builder.add_node(
        "orchestrator",
        _resilient(orchestrator_node, "Orchestrator & Profiler", {"brief": {}}),
    )
    builder.add_node("specialists", parallel_specialists_node)
    builder.add_node(
        "checker",
        _resilient(checker_node, "Executive Bar Reviewer", {"review": {"verdict": "SKIPPED"}}),
    )
    builder.add_node("output_guard", output_guard_node)
    builder.add_node("email_dispatcher", email_dispatcher_node)

    builder.add_edge(START, "input_guard")
    builder.add_conditional_edges(
        "input_guard",
        lambda state: "blocked" if state.get("blocked") else "ok",
        {"blocked": END, "ok": "orchestrator"},
    )
    builder.add_edge("orchestrator", "specialists")
    builder.add_edge("specialists", "checker")
    builder.add_conditional_edges(
        "checker",
        route_after_checker,
        {"revise": "specialists", "done": "output_guard"},
    )
    builder.add_edge("output_guard", "email_dispatcher")
    builder.add_edge("email_dispatcher", END)
    return builder.compile()


def evaluate_mock_answer(
    api_key: str,
    profile: dict[str, Any],
    question: str,
    user_answer: str,
) -> dict[str, Any]:
    """Mock Executive Panelist: grades a user's practice answer and provides an upgraded version."""
    guard = safety.check("input", f"{question}\n{user_answer}", resolve_openai_api_key(api_key), "practice answer")
    if not guard["allowed"]:
        return {"blocked": guard["rail"]}
    llm = get_openai_llm(api_key, temperature=0.2, max_tokens=2000)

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
