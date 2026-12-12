"""HTML email for the CI Leader playbook.

Gmail drops SVG, scripts and much of <style>, so every "infographic" here is
built from tables with inline styles.
"""

from __future__ import annotations

import html
import re
from typing import Any

NAVY, TEAL, BLUE, AMBER, RED, GREEN, PURPLE = (
    "#0f172a", "#0f766e", "#1d4ed8", "#b45309", "#b91c1c", "#15803d", "#6d28d9",
)
INK, MUTED, LINE, SOFT = "#1e293b", "#64748b", "#e2e8f0", "#f8fafc"
PHASE_COLORS = (BLUE, TEAL, PURPLE)
FONT = "font-family:Segoe UI,Helvetica,Arial,sans-serif;"


def _t(value: Any) -> str:
    """Escape model text, keeping **bold** and line breaks."""
    text = html.escape(str(value if value not in (None, "") else "—").strip())
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    return text.replace("\n", "<br>")


def _table(inner: str, style: str = "") -> str:
    return (
        '<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" '
        f'style="border-collapse:separate;{style}">{inner}</table>'
    )


def _row(inner: str, style: str = "padding:0 24px;") -> str:
    return f'<tr><td style="{FONT}{style}">{inner}</td></tr>'


def _section(number: int, title: str, subtitle: str, color: str) -> str:
    badge = (
        f'<td width="40" valign="middle"><div style="width:32px;height:32px;line-height:32px;'
        f'border-radius:16px;background:{color};color:#ffffff;text-align:center;font-weight:700;'
        f'font-size:15px;">{number}</div></td>'
    )
    label = (
        f'<td valign="middle" style="{FONT}"><div style="font-size:19px;font-weight:700;color:{NAVY};">{title}</div>'
        f'<div style="font-size:12px;color:{MUTED};">{subtitle}</div></td>'
    )
    return _row(
        _table(f"<tr>{badge}{label}</tr>", f"border-bottom:3px solid {color};padding-bottom:8px;"),
        "padding:30px 24px 14px;",
    )


def _label(text: str, color: str = MUTED) -> str:
    return (
        f'<div style="font-size:11px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;'
        f'color:{color};margin:0 0 6px;">{text}</div>'
    )


def _bullets(items: list[Any], marker: str, color: str) -> str:
    rows = "".join(
        f'<tr><td width="20" valign="top" style="{FONT}color:{color};font-weight:700;font-size:14px;'
        f'padding:2px 0;">{marker}</td><td style="{FONT}font-size:14px;line-height:1.5;color:{INK};'
        f'padding:2px 0;">{_t(item)}</td></tr>'
        for item in items
    )
    return _table(rows)


def _callout(title: str, body: Any, color: str, background: str) -> str:
    return _table(
        f'<tr><td style="{FONT}border-left:4px solid {color};background:{background};padding:10px 14px;'
        f'font-size:14px;line-height:1.55;color:{INK};">{_label(title, color)}{_t(body)}</td></tr>',
        "margin-top:10px;",
    )


def _numbered_cards(items: list[Any], color: str, background: str) -> str:
    rows = "".join(
        f'<tr><td width="34" align="center" style="{FONT}background:{color};color:#ffffff;font-weight:700;'
        f'border-radius:6px 0 0 6px;">{i}</td><td style="{FONT}background:{background};padding:9px 12px;'
        f'font-size:14px;line-height:1.45;color:{INK};border-radius:0 6px 6px 0;">{_t(item)}</td></tr>'
        for i, item in enumerate(items, 1)
    )
    return _table(rows, "border-spacing:0 6px;")


def _score_card(review: dict[str, Any]) -> str:
    try:
        score = max(0, min(10, int(review.get("score"))))
    except (TypeError, ValueError):
        return ""
    color = GREEN if score >= 8 else AMBER if score >= 6 else RED
    bar = "".join(
        f'<td height="14" style="background:{color if i < score else LINE};border-radius:3px;'
        f'font-size:1px;line-height:14px;">&nbsp;</td>'
        for i in range(10)
    )
    head = (
        f'<tr><td style="{FONT}">{_label("Executive readiness score")}</td>'
        f'<td align="right" style="{FONT}font-size:26px;font-weight:800;color:{color};">{score}'
        f'<span style="font-size:14px;color:{MUTED};">/10 &nbsp;{html.escape(str(review.get("verdict", "")))}</span></td></tr>'
    )
    card = _table(head) + _table(f"<tr>{bar}</tr>", "border-spacing:3px 0;margin-top:6px;")
    return _row(card, "padding:20px 24px 0;")


def _stat_tiles(stats: list[tuple[int, str, str]]) -> str:
    cells = "".join(
        f'<td width="{100 // len(stats)}%" align="center" style="{FONT}background:{SOFT};border:1px solid {LINE};'
        f'border-top:4px solid {color};border-radius:6px;padding:10px 4px;">'
        f'<div style="font-size:24px;font-weight:800;color:{color};">{value}</div>'
        f'<div style="font-size:11px;color:{MUTED};">{name}</div></td>'
        for value, name, color in stats
    )
    return _row(_table(f"<tr>{cells}</tr>", "border-spacing:6px 0;"), "padding:14px 18px 0;")


def _timeline(phases: list[dict[str, Any]]) -> str:
    cells = ""
    for i, phase in enumerate(phases[:3]):
        color = PHASE_COLORS[i % 3]
        cells += (
            f'<td width="33%" valign="top" align="center" style="{FONT}background:{color};border-radius:6px;'
            f'padding:12px 8px;color:#ffffff;"><div style="font-size:16px;font-weight:800;">'
            f'DAY {i * 30 + 1}–{(i + 1) * 30} {"&#9654;" if i < 2 else "&#9873;"}</div>'
            f'<div style="font-size:12px;line-height:1.4;margin-top:6px;">{_t(phase.get("theme"))}</div></td>'
        )
    return _row(_table(f"<tr>{cells}</tr>", "border-spacing:6px 0;"), "padding:0 18px 6px;")


def _star_body(body: str, color: str) -> str:
    """Render the lines of one STAR part as bullets."""
    points = [re.sub(r"^\s*(?:[-•]|\*(?!\*)|\d+[.)])\s*", "", line).strip() for line in body.strip().split("\n")]
    points = [p for p in points if p]
    return _bullets(points, "&#8226;", color) if points else _t(body)


def _star(text: Any) -> str:
    """Split a STAR answer into labelled blocks when the model labelled it."""
    raw = str(text or "").strip()
    parts = re.split(r"(?:^|(?<=\n)|(?<=[.!?] ))\**\b(Situation|Task|Action|Actions|Result|Results)\b\s*(?:\([STAR]\))?\s*\**\s*[:–—]\**", raw)
    if len(parts) < 5:
        return f'<div style="font-size:14px;line-height:1.6;color:{INK};">{_t(raw)}</div>'
    colors = {"S": BLUE, "T": PURPLE, "A": TEAL, "R": GREEN}
    rows = ""
    if parts[0].strip():
        rows += f'<tr><td colspan="2" style="{FONT}font-size:14px;color:{INK};">{_t(parts[0])}</td></tr>'
    for name, body in zip(parts[1::2], parts[2::2]):
        letter = name[0]
        rows += (
            f'<tr><td width="34" valign="top"><div style="{FONT}width:26px;height:26px;line-height:26px;'
            f'border-radius:13px;background:{colors[letter]};color:#ffffff;text-align:center;'
            f'font-weight:700;font-size:13px;">{letter}</div></td><td style="{FONT}font-size:14px;'
            f'line-height:1.55;color:{INK};"><strong style="color:{colors[letter]};">{name.rstrip("s")}</strong><br>'
            f'{_star_body(body, colors[letter])}</td></tr>'
        )
    return _table(rows, "border-spacing:0 8px;")


def _question_card(number: int, qa: dict[str, Any]) -> str:
    head = _row(
        f'<div style="font-size:11px;font-weight:700;letter-spacing:.8px;text-transform:uppercase;color:#99f6e4;">'
        f'Question {number} · {_t(qa.get("category"))}</div>'
        f'<div style="font-size:16px;font-weight:700;line-height:1.4;color:#ffffff;margin-top:4px;">'
        f'{_t(qa.get("question"))}</div>',
        f"background:{NAVY};padding:14px 16px;border-radius:8px 8px 0 0;",
    )
    body = _row(
        f'<div style="font-size:13px;color:{MUTED};margin-bottom:12px;"><strong>What they are testing:</strong> '
        f'{_t(qa.get("why_they_ask"))}</div>'
        + _label("Model answer (STAR)", TEAL)
        + _star(qa.get("star_response"))
        + _callout("Pro tip", qa.get("pro_tip"), GREEN, "#f0fdf4")
        + _callout("Likely follow-up", qa.get("follow_up_probe"), AMBER, "#fffbeb"),
        f"border:1px solid {LINE};border-top:0;padding:14px 16px;border-radius:0 0 8px 8px;",
    )
    return _row(_table(head + body), "padding:0 24px 18px;")


def _phase_card(index: int, phase: dict[str, Any]) -> str:
    color = PHASE_COLORS[index % 3]
    head = _row(
        f'<div style="font-size:16px;font-weight:700;color:#ffffff;">{_t(phase.get("phase_name"))}</div>'
        f'<div style="font-size:13px;color:#e2e8f0;">{_t(phase.get("theme"))}</div>',
        f"background:{color};padding:12px 16px;border-radius:8px 8px 0 0;",
    )
    blocks = ""
    for title, key, marker in (
        ("Objectives", "objectives", "&#9678;"),
        ("Key actions", "key_actions", "&#9654;"),
        ("Deliverables", "deliverables", "&#9632;"),
        ("Success measures", "success_kpis", "&#10003;"),
    ):
        if phase.get(key):
            blocks += f'<div style="margin-bottom:12px;">{_label(title, color)}{_bullets(phase[key], marker, color)}</div>'
    blocks += _callout("Stakeholder rhythm", phase.get("stakeholder_cadence"), color, SOFT)
    body = _row(blocks, f"border:1px solid {LINE};border-top:0;padding:14px 16px;border-radius:0 0 8px 8px;")
    return _row(_table(head + body), "padding:0 24px 18px;")


def build_playbook_html(state: dict[str, Any]) -> str:
    """Return the playbook as a Gmail-safe HTML document."""
    profile = state.get("profile") or {}
    brief = state.get("brief") or {}
    review = state.get("review") or {}
    roadmap = state.get("roadmap") or {}
    questions = (state.get("interview_pack") or {}).get("questions") or []
    phases = roadmap.get("phases") or []
    kpis = brief.get("north_star_kpis") or []
    pains = brief.get("top_pain_points") or []
    stakeholders = brief.get("key_stakeholders") or []

    rows = _row(
        '<div style="font-size:12px;letter-spacing:1.2px;text-transform:uppercase;color:#99f6e4;">'
        "Executive Prep Playbook</div>"
        '<div style="font-size:24px;font-weight:800;line-height:1.3;color:#ffffff;margin-top:6px;">'
        f'{_t(brief.get("target_archetype") or "Global Continuous Improvement Leader")}</div>',
        f"background:{NAVY};padding:26px 24px;border-bottom:5px solid {TEAL};",
    )
    rows += _score_card(review)

    stats = [
        (len(items), name, color)
        for items, name, color in (
            (pains, "Pain points", RED),
            (kpis, "North Star KPIs", TEAL),
            (questions, "Interview Qs", BLUE),
            (phases, "Plan phases", PURPLE),
        )
        if items
    ]
    if stats:
        rows += _stat_tiles(stats)

    number = 1
    rows += _section(number, "Your profile", "What this playbook is tailored to", NAVY)
    profile_rows = "".join(
        f'<tr><td width="30%" valign="top" style="{FONT}background:{SOFT};padding:8px 12px;font-size:12px;'
        f'font-weight:700;color:{MUTED};border-bottom:1px solid {LINE};">{name}</td>'
        f'<td style="{FONT}padding:8px 12px;font-size:14px;color:{INK};border-bottom:1px solid {LINE};">'
        f"{_t(profile.get(key))}</td></tr>"
        for name, key in (
            ("Industry", "industry"),
            ("Scale", "company_scale"),
            ("CI maturity", "ci_maturity"),
            ("Background", "candidate_background"),
            ("Mandate", "primary_mandate"),
        )
    )
    rows += _row(_table(profile_rows, f"border:1px solid {LINE};border-radius:6px;"))

    if brief:
        number += 1
        rows += _section(number, "Executive brief", "The problems, the measures and the people", RED)
        if pains:
            rows += _row(_label("Top pain points", RED) + _numbered_cards(pains, RED, "#fef2f2"))
        if kpis:
            rows += _row(_label("North Star KPIs", TEAL) + _numbered_cards(kpis, TEAL, "#f0fdfa"), "padding:14px 24px 0;")
        if stakeholders:
            rows += _row(
                _label("Key stakeholders", BLUE) + _bullets(stakeholders, "&#9679;", BLUE), "padding:14px 24px 0;"
            )

    if phases:
        number += 1
        rows += _section(number, "30-60-90 day plan", "Roadmap at a glance, then the detail", TEAL)
        rows += _timeline(phases)
        if roadmap.get("executive_summary"):
            rows += _row(
                _callout("Executive thesis", roadmap["executive_summary"], TEAL, "#f0fdfa"), "padding:0 24px 18px;"
            )
        rows += "".join(_phase_card(i, phase) for i, phase in enumerate(phases))
        if roadmap.get("risk_mitigations"):
            rows += _row(
                _label("Risks and how to handle them", AMBER)
                + _numbered_cards(roadmap["risk_mitigations"], AMBER, "#fffbeb")
            )

    if questions:
        number += 1
        rows += _section(number, "Interview practice", f"{len(questions)} questions with model answers", BLUE)
        rows += "".join(_question_card(i, qa) for i, qa in enumerate(questions, 1))

    rows += _row(
        "Generated by Global CI Studio. Check figures in model answers against your own results before using them.",
        f"padding:24px;font-size:12px;color:{MUTED};text-align:center;border-top:1px solid {LINE};",
    )

    card = _table(rows, "max-width:680px;background:#ffffff;margin:0 auto;")
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"></head>'
        f'<body style="margin:0;padding:12px 0;background:#eef2f7;">{card}</body></html>'
    )
