"""
Streamlit App: Global Continuous Improvement (CI) Leader — Multi-Agent Career & Transformation Suite
Powered by OpenAI + LangGraph.
"""

from __future__ import annotations

import importlib
import inspect

import streamlit as st

import ci_agents

if not hasattr(ci_agents, "input_guard_node"):  # stale module after a hot reload
    importlib.reload(ci_agents)

from ci_agents import (
    OPENAI_MODEL,
    build_ci_graph,
    build_playbook_markdown,
    evaluate_mock_answer,
    resolve_openai_api_key,
    resolve_secret,
    send_playbook_email,
)

# Ensure hot-reloads on Streamlit Cloud pick up updated ci_agents signatures
if "webhook_url_override" not in inspect.signature(send_playbook_email).parameters:
    importlib.reload(ci_agents)
    from ci_agents import (
        OPENAI_MODEL,
        build_ci_graph,
        build_playbook_markdown,
        evaluate_mock_answer,
        resolve_openai_api_key,
        resolve_secret,
        send_playbook_email,
    )

from dashboard_ui import render_observability_tab, render_quality_tab
from quality_evals import evaluate_playbook

st.set_page_config(
    page_title="Global CI Leader — Multi-Agent Prep Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Subtle Executive Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f4c5c 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255,255,255,0.12);
    }
    .hero-box h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0;
        color: #cbd5e1;
        font-size: 0.98rem;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.18);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-right: 0.4rem;
        margin-top: 0.5rem;
    }
    .phase-card {
        background: #f8fafc;
        border-left: 5px solid #0f4c5c;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_compiled_graph():
    return build_ci_graph()


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-box">
        <h1>🎯 Global Continuous Improvement Leader — Multi-Agent Prep Studio</h1>
        <p>Hybrid Multi-Agent System (Orchestrator → Parallel Specialists → Maker-Checker Gate + Mock Panelist) powered by OpenAI <code>{OPENAI_MODEL}</code></p>
        <span class="badge">Orchestrator + Router</span>
        <span class="badge">Parallel Level-2 Specialists</span>
        <span class="badge">Maker-Checker Reflection</span>
        <span class="badge">Mock C-Suite Panelist</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Role & Context Profile")

    detected_key = resolve_openai_api_key()
    if detected_key:
        st.success("OpenAI API key loaded from environment / secrets.", icon="✅")
        manual_key = ""
    else:
        st.warning("No OPENAI_API_KEY detected in .env or secrets.toml.", icon="⚠️")
        manual_key = st.text_input("Enter OpenAI API Key", type="password")

    industry = st.selectbox(
        "Industry / Vertical",
        [
            "Global Manufacturing & Supply Chain",
            "Automotive / Discrete Manufacturing",
            "Pharma, Life Sciences & MedTech",
            "BFSI / Global Shared Services (GBS)",
            "Retail, E-Commerce & Logistics",
            "Energy, Chemicals & Process Industry",
        ],
    )
    company_scale = st.selectbox(
        "Company Scale & Footprint",
        [
            "Fortune 500 Multi-Site Global (20+ sites, 4+ regions)",
            "Mid-Market Global Enterprise (5–15 sites)",
            "PE-Backed High-Growth / M&A Integration",
            "Digital-First Enterprise / Global Capability Center",
        ],
    )
    ci_maturity = st.selectbox(
        "Current CI Maturity",
        [
            "Ad-hoc / Siloed (Pocket Lean events, no global governance)",
            "Intermediate (Certified Belts exist, weak CFO ROI linkage)",
            "Mature Turnaround (Re-energizing OpEx + Digital/AI CI)",
        ],
    )
    candidate_background = st.text_input(
        "Your Background / Credentials",
        value="Lean Six Sigma Master Black Belt, 12+ yrs leading multi-site OpEx & Margin Turnarounds",
    )
    primary_mandate = st.text_input(
        "Primary Mandate / Pain Points",
        value="15% COPQ reduction, OEE uplift, lead-time compression, Hoshin Kanri & AI-enabled CI",
    )
    custom_context = st.text_area(
        "Extra Context (Optional)",
        placeholder="e.g., Interviewing with COO & CHRO next week; company recently acquired 3 plants in Europe...",
        height=80,
    )

    mode_label = st.radio(
        "Execution Mode",
        [
            "Full Career Prep Suite (Parallel)",
            "Interview Questions & STAR Only",
            "30-60-90 Day Blueprint Only",
        ],
    )
    mode_map = {
        "Full Career Prep Suite (Parallel)": "full",
        "Interview Questions & STAR Only": "interview_only",
        "30-60-90 Day Blueprint Only": "plan_only",
    }

    st.divider()
    st.subheader("✉️ Email Delivery")
    recipient_email = st.text_input(
        "Your Email Address",
        placeholder="you@gmail.com",
        help="When provided, the Email Dispatcher Agent sends the full playbook to this address after the run.",
    )
    send_email = st.checkbox("Send playbook to my email on run", value=True)

    has_https_email = bool(
        resolve_secret("GMAIL_WEBHOOK_URL")
        or resolve_secret("GMAIL_MCP_URL")
        or resolve_secret("RESEND_API_KEY")
    )
    manual_webhook_url = ""
    manual_resend_key = ""
    manual_gmail_sender = ""
    manual_gmail_pass = ""
    if has_https_email:
        st.caption("✅ HTTPS email transport configured via secrets.")
    else:
        st.caption("⚠️ No HTTPS email transport (`GMAIL_WEBHOOK_URL` or `RESEND_API_KEY`) in secrets.")
        with st.expander("Configure Email Transport (HTTPS for Cloud)", expanded=False):
            st.caption("Streamlit Cloud blocks SMTP ports 465/587. Use a Gmail Apps Script Webhook or Resend API (HTTPS 443).")
            manual_webhook_url = st.text_input(
                "Gmail Webhook / MCP URL (HTTPS)",
                placeholder="https://script.google.com/macros/s/.../exec",
            )
            manual_resend_key = st.text_input(
                "OR Resend API Key (HTTPS)",
                type="password",
                placeholder="re_...",
            )
            manual_gmail_sender = st.text_input("OR Local Sender Gmail", placeholder="yourname@gmail.com")
            manual_gmail_pass = st.text_input(
                "16-char Google App Password",
                type="password",
                help="Works locally; blocked by Streamlit Cloud outbound SMTP firewall.",
            )

    auto_eval = st.checkbox(
        "Run DeepEval after each run",
        value=True,
        help="Scores the playbook automatically. Adds about a minute and some OpenAI cost.",
    )

    run_btn = st.button("🚀 Run Multi-Agent Studio", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Execute Multi-Agent Graph
# ---------------------------------------------------------------------------
if "ci_result" not in st.session_state:
    st.session_state.ci_result = None
if "mock_eval" not in st.session_state:
    st.session_state.mock_eval = None
if "quality" not in st.session_state:
    st.session_state.quality = None


def run_evaluations(result: dict, api_key: str) -> None:
    try:
        st.session_state.quality = evaluate_playbook(result, api_key)
    except Exception as exc:
        st.session_state.quality = None
        st.warning(f"Evaluations could not run ({type(exc).__name__}). The playbook is unaffected.")


if run_btn:
    effective_key = resolve_openai_api_key(manual_key)
    if not effective_key:
        st.error("Please provide a valid `OPENAI_API_KEY` in `.streamlit/secrets.toml`, `.env`, or the sidebar.")
    else:
        profile = {
            "industry": industry,
            "company_scale": company_scale,
            "ci_maturity": ci_maturity,
            "candidate_background": candidate_background,
            "primary_mandate": primary_mandate,
            "custom_context": custom_context or "None provided",
        }
        initial_state = {
            "api_key": effective_key,
            "profile": profile,
            "mode": mode_map[mode_label],
            "recipient_email": recipient_email.strip(),
            "send_email": bool(send_email and recipient_email.strip()),
            "gmail_sender": manual_gmail_sender.strip(),
            "gmail_app_password": manual_gmail_pass.strip(),
            "webhook_url": manual_webhook_url.strip(),
            "resend_api_key": manual_resend_key.strip(),
            "brief": {},
            "interview_pack": {},
            "roadmap": {},
            "review": {},
            "email_status": {},
            "revision_round": 0,
            "trace_log": [],
            "blocked": False,
            "guardrails": [],
        }
        with st.status("Running Multi-Agent LangGraph Pipeline on OpenAI...", expanded=True) as status:
            st.write("1️⃣ **Orchestrator** calibrating executive profile & KPIs...")
            graph = get_compiled_graph()
            result = graph.invoke(initial_state)
            st.write("2️⃣ **Parallel Level-2 Specialists** & **Maker-Checker Gate** finished!")
            status.update(label="Multi-Agent Pipeline Complete!", state="complete", expanded=False)

        st.session_state.ci_result = result
        st.session_state.mock_eval = None
        st.session_state.quality = None
        if auto_eval and not result.get("blocked"):
            with st.spinner("Running automated DeepEval scoring..."):
                run_evaluations(result, effective_key)

# ---------------------------------------------------------------------------
# Display Results
# ---------------------------------------------------------------------------
res = st.session_state.ci_result

if res is None or res.get("blocked"):
    start_tab, quality_tab, observe_tab = st.tabs(["🚀 Studio", "🛡️ Guardrails & Evals", "📈 Observability"])
    with start_tab:
        if res:
            blocked_by = ", ".join(g["rail"] for g in res["guardrails"] if not g["allowed"])
            st.error(f"⛔ The safety guardrail stopped this run ({blocked_by}). Edit your profile text and run again.")
        st.info(
            "👈 Configure your **Global CI Leader** profile in the sidebar and click **Run Multi-Agent Studio** "
            "to generate your tailored Interview Q&A, 30-60-90 Day Transformation Plan, and Executive Bar Review."
        )
        with st.expander("🏗️ Why Multi-Agent Architecture? (Click to view design benefits)", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.markdown("**1. Orchestrator / Router**\nDiagnoses industry maturity & produces a shared Calibration Brief.")
            c2.markdown("**2. Parallel Specialists**\nInterview Strategist & 30-60-90 Architect run concurrently (~2x faster).")
            c3.markdown("**3. Maker-Checker Loop**\nExecutive Bar Reviewer scores rigor (1–10) and triggers refinement if < 8.")
            c4.markdown("**4. Mock C-Suite Panelist**\nGrades your live practice answers & upgrades them to 10/10 STAR.")
    with quality_tab:
        render_quality_tab(res, None)
    with observe_tab:
        render_observability_tab()
else:
    brief = res.get("brief", {})
    pack = res.get("interview_pack", {})
    roadmap = res.get("roadmap", {})
    review = res.get("review", {})
    email_status = res.get("email_status", {})
    traces = res.get("trace_log", [])

    if email_status.get("sent"):
        st.success(f"✉️ {email_status.get('message')} ({email_status.get('channel')})")
    elif email_status.get("channel") not in (None, "skipped"):
        st.warning(f"✉️ {email_status.get('message')}")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
        [
            "🧭 Executive Brief & Trace",
            "🎤 Interview Questions & STAR",
            "📅 30-60-90 Day Blueprint",
            "🧪 Mock Executive Panelist",
            "📥 Export & Architecture",
            "🛡️ Guardrails & Evals",
            "📈 Observability",
        ]
    )

    # --- TAB 1: Brief & Trace ---
    with tab1:
        m1, m2, m3 = st.columns(3)
        m1.metric("Target Archetype", brief.get("target_archetype", "N/A"))
        m2.metric(
            "Executive Bar Score",
            f"{review.get('score', '-')}/10",
            delta=review.get("verdict", ""),
        )
        m3.metric("Agent Steps Executed", len(traces))

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("🔥 Top Operational Pain Points")
            for p in brief.get("top_pain_points", []):
                st.markdown(f"- {p}")
            st.subheader("🤝 Critical Stakeholders")
            for s in brief.get("key_stakeholders", []):
                st.markdown(f"- {s}")
        with col_b:
            st.subheader("📊 North Star KPIs")
            for k in brief.get("north_star_kpis", []):
                st.markdown(f"- {k}")
            st.subheader("🛡️ Maker-Checker Review")
            for st_item in review.get("strengths", []):
                st.markdown(f"✅ {st_item}")
            if review.get("gaps_or_critique"):
                st.caption(f"Reviewer Note: {review['gaps_or_critique']}")

        st.divider()
        st.subheader("⚡ Live Multi-Agent Execution Trace")
        for idx, t in enumerate(traces, 1):
            st.markdown(
                f"**{idx}. {t['agent']}** (`{t['pattern']}`) — "
                f"⏱️ `{t['duration_s']}s` | Status: **{t['status']}**  \n"
                f"↳ {t['summary']}"
            )

    # --- TAB 2: Interview Q&A ---
    with tab2:
        questions = pack.get("questions", [])
        if not questions:
            st.info("No interview questions in this run: skipped by the execution mode, or the agent failed or was withheld (see the trace).")
        else:
            categories = ["All"] + sorted({q.get("category", "General") for q in questions})
            chosen_cat = st.selectbox("Filter by Competency Category", categories)
            filtered = [q for q in questions if chosen_cat == "All" or q.get("category") == chosen_cat]

            for i, qa in enumerate(filtered, 1):
                with st.expander(f"Q{i}. [{qa.get('category')}] {qa.get('question')}", expanded=(i == 1)):
                    st.markdown(f"**🎯 What the Panel is Testing:** {qa.get('why_they_ask')}")
                    st.markdown("**💬 Model Executive STAR Response:**")
                    st.write(qa.get("star_response"))
                    c_tip, c_probe = st.columns(2)
                    c_tip.info(f"**💡 Pro Tip:** {qa.get('pro_tip')}")
                    c_probe.warning(f"**⚡ Follow-Up Curveball:** {qa.get('follow_up_probe')}")

    # --- TAB 3: 30-60-90 Day Blueprint ---
    with tab3:
        phases = roadmap.get("phases", [])
        if not phases:
            st.info("No 30-60-90 plan in this run: skipped by the execution mode, or the agent failed or was withheld (see the trace).")
        else:
            st.success(f"**Executive Thesis:** {roadmap.get('executive_summary', '')}")
            cols = st.columns(len(phases))
            for col, phase in zip(cols, phases):
                with col:
                    st.markdown(
                        f"<div class='phase-card'><h4>{phase.get('phase_name')}</h4>"
                        f"<em>{phase.get('theme')}</em></div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown("**🎯 Objectives**")
                    for o in phase.get("objectives", []):
                        st.markdown(f"- {o}")
                    st.markdown("**⚙️ Key Actions**")
                    for a in phase.get("key_actions", []):
                        st.markdown(f"- {a}")
                    st.markdown(f"**🗓️ Cadence:** {phase.get('stakeholder_cadence')}")
                    st.markdown("**📦 Deliverables**")
                    for d in phase.get("deliverables", []):
                        st.markdown(f"- {d}")
                    st.markdown("**📈 Success KPIs**")
                    for k in phase.get("success_kpis", []):
                        st.markdown(f"- {k}")

            st.divider()
            st.subheader("⚠️ Transformation Risk Mitigations")
            for r in roadmap.get("risk_mitigations", []):
                st.markdown(f"- {r}")

    # --- TAB 4: Mock Executive Panelist ---
    with tab4:
        st.subheader("🧪 Practice with the Mock C-Suite Panelist")
        st.caption("Select a generated question (or write your own), draft your response, and get graded on executive presence & metric rigor.")

        q_options = [q["question"] for q in pack.get("questions", [])]
        q_options.append("Custom Question...")
        selected_q = st.selectbox("Select Interview Question", q_options)
        if selected_q == "Custom Question...":
            selected_q = st.text_input(
                "Enter your custom question",
                value="How do you convince skeptical Plant General Managers to adopt global CI standards without triggering initiative fatigue?",
            )

        user_draft = st.text_area(
            "Your Practice Answer (STAR/CAR)",
            height=160,
            placeholder="Describe Situation, Task, Action, and Quantified Results...",
        )
        if st.button("⚖️ Evaluate My Answer", type="primary"):
            if not user_draft.strip():
                st.warning("Please enter your practice answer first.")
            else:
                effective_key = resolve_openai_api_key(manual_key)
                with st.spinner("Mock Executive Panelist is grading your response..."):
                    st.session_state.mock_eval = evaluate_mock_answer(
                        effective_key, res["profile"], selected_q, user_draft
                    )

        if st.session_state.mock_eval and st.session_state.mock_eval.get("blocked"):
            st.error(f"⛔ Blocked by safety guardrail: {st.session_state.mock_eval['blocked']}.")
        elif st.session_state.mock_eval:
            ev = st.session_state.mock_eval
            st.metric("Executive Readiness Score", f"{ev.get('score')}/10")
            c1, c2 = st.columns(2)
            c1.info(f"**Executive Presence:** {ev.get('executive_presence')}")
            c2.info(f"**Metric Rigor:** {ev.get('metric_rigor')}")
            col_w, col_i = st.columns(2)
            with col_w:
                st.markdown("**✅ What Worked**")
                for w in ev.get("what_worked", []):
                    st.markdown(f"- {w}")
            with col_i:
                st.markdown("**🔧 Improvements Needed**")
                for imp in ev.get("improvements", []):
                    st.markdown(f"- {imp}")
            st.markdown("**🏆 Upgraded 10/10 Executive STAR Response:**")
            st.success(ev.get("upgraded_answer", ""))

    # --- TAB 5: Export & Architecture ---
    with tab5:
        st.subheader("📥 Download or Email Complete Prep Playbook")
        md_doc = build_playbook_markdown(res)
        col_dl, col_em = st.columns(2)
        with col_dl:
            st.download_button(
                label="⬇️ Download Playbook (.md)",
                data=md_doc,
                file_name="global_ci_leader_prep_playbook.md",
                mime="text/markdown",
                type="primary",
            )
        with col_em:
            if st.button("✉️ Send / Resend Playbook to Email"):
                target_addr = recipient_email.strip() or res.get("recipient_email", "")
                em_res = send_playbook_email(
                    target_addr,
                    res,
                    gmail_sender_override=manual_gmail_sender.strip(),
                    gmail_app_password_override=manual_gmail_pass.strip(),
                    webhook_url_override=manual_webhook_url.strip(),
                    resend_api_key_override=manual_resend_key.strip(),
                )
                if em_res.get("sent"):
                    st.success(em_res.get("message"))
                else:
                    st.warning(em_res.get("message"))
        st.divider()
        st.subheader("🏗️ Multi-Agent System Architecture")
        st.markdown(
            """
            ```
            START
              │
              ▼
            [0. Input Guardrail] (NeMo) ──(blocked)──► END
              │
              ▼
            [1. Orchestrator & Profiler]  ──► Produces CalibrationBrief (Pain points, KPIs, Stakeholders)
              │
              ▼
            [2. Parallel Level-2 Specialists] (ThreadPoolExecutor)
              ├──► Specialist A: Executive Interview Strategist (5 STAR Q&As + Probes)
              └──► Specialist B: 30-60-90 Day Transformation Architect (Phased Plan + Risks)
              │
              ▼
            [3. Maker-Checker Quality Gate] ──(score < 8, round < 1)──► Loop back to [2] with Critique
              │ (PASS / max rounds)
              ▼
            [4. Output Guardrail] (NeMo) ──(blocked)──► Regenerate once, else withhold
              │
              ▼
            [5. Email Dispatcher Agent]     ──► Sends Playbook via Gmail MCP (HTTPS) or Gmail SMTP
              │
              ▼
            END  (+ On-Demand Interactive Mock C-Suite Panelist)
            ```
            """
        )

    # --- TAB 6 & 7: Quality and observability ---
    with tab6:
        render_quality_tab(
            res,
            st.session_state.quality,
            on_evaluate=lambda: run_evaluations(res, resolve_openai_api_key(manual_key)),
        )
    with tab7:
        render_observability_tab()
