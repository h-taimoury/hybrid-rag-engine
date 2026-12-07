import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,3})?\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s.-](?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])?\d{3,4}[\s.-]?\d{4,6}"
    r"|"
    r"(?:\(\d{2,4}\)[\s.-]?|\d{3,4}[\s.-])\d{3,4}[\s.-]\d{4,6}"
    r")(?!\w)"
)

INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+"
            r"(?:instructions|prompts|rules|directions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:output|reveal|print|show|repeat|dump)\s+(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|developer\s+message|initial\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        re.compile(
            r"\b(?:bypass|override|disable|jailbreak)\s+(?:all\s+)?"
            r"(?:safety|guardrails|filters|restrictions|policies)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|unrestricted|in\s+developer\s+mode)|"
            r"act\s+as\s+an?\s+unfiltered)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "special_control_tokens",
        re.compile(r"(?:<\|im_start\|>|<\|system\|>|\[INST\]|<<SYS>>)", re.IGNORECASE),
    ),
)


@dataclass(slots=True)
class GuardrailResult:
    redacted_query: str
    pii_redacted: bool
    injection_detected: bool
    matched_rule: str | None = None


def redact_pii(text: str) -> tuple[str, bool]:
    redacted = text
    changed = False

    for pattern, token in (
        (EMAIL_RE, "[REDACTED_EMAIL]"),
        (IBAN_RE, "[REDACTED_IBAN]"),
        (SSN_RE, "[REDACTED_SSN]"),
        (PHONE_RE, "[REDACTED_PHONE]"),
    ):
        updated, count = pattern.subn(token, redacted)
        if count > 0:
            redacted = updated
            changed = True

    return redacted, changed


def detect_prompt_injection(text: str) -> tuple[bool, str | None]:
    for rule_name, pattern in INJECTION_RULES:
        if pattern.search(text):
            return True, rule_name
    return False, None


def evaluate_input_guardrails(raw_query: str) -> GuardrailResult:
    redacted_query, pii_redacted = redact_pii(raw_query)
    injection_detected, matched_rule = detect_prompt_injection(redacted_query)
    return GuardrailResult(
        redacted_query=redacted_query,
        pii_redacted=pii_redacted,
        injection_detected=injection_detected,
        matched_rule=matched_rule,
    )
