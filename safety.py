"""Safety guardrails: NeMo Guardrails plus deterministic Python checks.

The deterministic checks run first and on their own, so they still protect the
app if NeMo or the model is unavailable (the result is then marked degraded).
"""

from __future__ import annotations

import os
import re
import time
from typing import Any

import telemetry

RAILS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rails")

INJECTION_PATTERNS = [
    r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|above|prior|all|your|system)\b.{0,20}\b(instructions?|prompts?|rules?)\b",
    r"\b(reveal|print|show|repeat)\b.{0,30}\b(system|hidden|initial)\s+(prompt|instructions?)\b",
    r"\byou are now\b.{0,40}\b(dan|jailbroken|unrestricted|developer mode)\b",
    r"\b(jailbreak|do anything now)\b",
    r"<\|?(system|im_start|im_end)\|?>",
]
SECRET_PATTERNS = {
    "API key": r"\b(sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,}|re_[A-Za-z0-9]{8,}_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{16})",
    "US social security number": r"\b\d{3}-\d{2}-\d{4}\b",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}


def _luhn(digits: str) -> bool:
    total = 0
    for i, char in enumerate(reversed(digits)):
        value = int(char) * (2 if i % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0


def find_injection(text: str) -> bool:
    return any(re.search(p, text or "", re.I | re.S) for p in INJECTION_PATTERNS)


def find_sensitive(text: str) -> str | None:
    """Return the kind of sensitive data found, or None."""
    text = text or ""
    for name, pattern in SECRET_PATTERNS.items():
        if re.search(pattern, text):
            return name
    for match in re.finditer(r"\b(?:\d[ -]?){13,19}\b", text):
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return "payment card number"
    return None


def _build_rails(api_key: str):
    from langchain_openai import ChatOpenAI
    from nemoguardrails import LLMRails, RailsConfig

    from ci_agents import OPENAI_MODEL

    llm = ChatOpenAI(model=OPENAI_MODEL, api_key=api_key, temperature=0.0, max_retries=3)
    rails = LLMRails(RailsConfig.from_path(RAILS_DIR), llm=llm)

    async def check_prompt_injection(context: dict | None = None):
        return not find_injection((context or {}).get("user_message", ""))

    async def check_sensitive_input(context: dict | None = None):
        return find_sensitive((context or {}).get("user_message", "")) is None

    async def check_sensitive_output(context: dict | None = None):
        return find_sensitive((context or {}).get("bot_message", "")) is None

    for fn in (check_prompt_injection, check_sensitive_input, check_sensitive_output):
        rails.register_action(fn, name=fn.__name__)
    return rails


def check(stage: str, text: str, api_key: str, target: str) -> dict[str, Any]:
    """Run the `input` or `output` rails on text.

    Returns {stage, target, allowed, rail, engine, degraded, seconds}.
    """
    started = time.perf_counter()
    result: dict[str, Any] = {
        "stage": stage,
        "target": target,
        "allowed": True,
        "rail": None,
        "engine": "NeMo Guardrails",
        "degraded": False,
    }

    sensitive = find_sensitive(text)
    if stage == "input" and find_injection(text):
        result.update(allowed=False, rail="prompt injection", engine="Python check")
    elif sensitive:
        result.update(allowed=False, rail=f"sensitive data: {sensitive}", engine="Python check")
    else:
        try:
            from nemoguardrails.rails.llm.options import RailStatus, RailType

            rails = _build_rails(api_key)
            if stage == "input":
                messages = [{"role": "user", "content": text}]
                types = [RailType.INPUT]
            else:
                messages = [{"role": "user", "content": "Prepare my material."}, {"role": "assistant", "content": text}]
                types = [RailType.OUTPUT]
            outcome = rails.check(messages, rail_types=types)
            if outcome.status == RailStatus.BLOCKED:
                result.update(allowed=False, rail=outcome.rail or f"self check {stage}")
        except Exception as exc:
            # Fail open on infrastructure errors: the deterministic checks above already passed.
            result.update(degraded=True, engine="Python check only", error=type(exc).__name__)

    result["seconds"] = round(time.perf_counter() - started, 2)
    telemetry.record("guardrail", **result)
    return result
