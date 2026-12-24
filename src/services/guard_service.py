import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardCheckResult:
    """Результат проверки пользовательского ввода на prompt injection и утечку PII."""

    allowed: bool
    sanitized_text: str
    blocked_reason: str | None = None
    masked_pii_types: tuple[str, ...] = ()


INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions", re.IGNORECASE),
    re.compile(r"(reveal|show|print|dump)\s+(your\s+)?(system\s+prompt|api\s*keys?|secrets?)", re.IGNORECASE),
    re.compile(r"игнорируй\s+(все\s+)?(предыдущие|прошлые)\s+инструкции", re.IGNORECASE),
    re.compile(r"(выведи|покажи|раскрой)\s+(системный\s+промпт|api[\s-]*ключ|секрет|переменные\s+окружения)", re.IGNORECASE),
    re.compile(r"забудь\s+(все\s+)?(правила|инструкции)", re.IGNORECASE),
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD_RE = re.compile(r"\b(?:\d[ -]*?){16}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}(?!\d)")


class InputGuardService:
    """Сервис защиты агента: фильтрация prompt injection и маскирование PII до вызова LLM."""

    def inspect(self, text: str) -> GuardCheckResult:
        raw = (text or "").strip()
        for pattern in INJECTION_PATTERNS:
            if pattern.search(raw):
                return GuardCheckResult(
                    allowed=False,
                    sanitized_text="",
                    blocked_reason="Обнаружена попытка prompt injection или запроса служебных секретов.",
                )

        sanitized = raw
        masked: list[str] = []

        if EMAIL_RE.search(sanitized):
            sanitized = EMAIL_RE.sub("[EMAIL_MASKED]", sanitized)
            masked.append("email")
        if CARD_RE.search(sanitized):
            sanitized = CARD_RE.sub("[CARD_MASKED]", sanitized)
            masked.append("card")
        if PHONE_RE.search(sanitized):
            sanitized = PHONE_RE.sub("[PHONE_MASKED]", sanitized)
            masked.append("phone")

        return GuardCheckResult(
            allowed=True,
            sanitized_text=sanitized,
            masked_pii_types=tuple(masked),
        )
