"""Live DeepEval regression suite. Costs OpenAI credit; skipped without OPENAI_API_KEY.

    uv run pytest tests/test_evals.py -s
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ci_agents  # noqa: E402  (loads .env)

KEY = ci_agents.resolve_openai_api_key()

GOLDEN_PROFILES = [
    {
        "industry": "BFSI / Global Shared Services (GBS)",
        "company_scale": "Fortune 500 Multi-Site Global (20+ sites)",
        "ci_maturity": "Ad-hoc / Siloed",
        "candidate_background": "Lean Six Sigma Master Black Belt, 12+ yrs",
        "primary_mandate": "15% COPQ reduction and lead-time compression",
    },
    {
        "industry": "Pharma, Life Sciences & MedTech",
        "company_scale": "Mid-Market Global Enterprise (5-15 sites)",
        "ci_maturity": "Intermediate (weak CFO ROI linkage)",
        "candidate_background": "Regional OpEx lead, 9 yrs",
        "primary_mandate": "OEE uplift with GMP compliance",
    },
]


@pytest.mark.skipif(not KEY, reason="OPENAI_API_KEY not set")
@pytest.mark.parametrize("profile", GOLDEN_PROFILES, ids=["bfsi", "pharma"])
def test_playbook_quality(profile):
    from quality_evals import evaluate_playbook

    state = ci_agents.build_ci_graph().invoke(
        {"api_key": KEY, "profile": profile, "mode": "full", "send_email": False, "recipient_email": "",
         "brief": {}, "interview_pack": {}, "roadmap": {}, "review": {}, "revision_round": 0,
         "trace_log": [], "guardrails": [], "blocked": False}
    )
    assert not state["blocked"]
    report = evaluate_playbook(state, KEY)
    for row in report["metrics"]:
        print(row["metric"], row["score"], row["reason"])
    failed = [r["metric"] for r in report["metrics"] if not r["passed"]]
    assert not failed, f"Metrics below threshold: {failed}"
