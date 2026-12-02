"""Credential-safe logging helpers for exchange clients."""
from __future__ import annotations

import logging
import re
import traceback
from typing import Any

_QUERY_SECRET = re.compile(
    r"(?i)([?&](?:client_secret|refresh_token|access_token|token|api[_-]?key|secret|password|signature)=)([^&#\s\"'<>]*)"
)
_ASSIGN_SECRET = re.compile(
    r"(?i)(\b(?:client_secret|refresh_token|access_token|api[_-]?key|password|secret)\b\s*[:=]\s*)([^\s,;&\"']+)"
)
_JSON_SECRET = re.compile(
    r"(?i)([\"'](?:client_secret|refresh_token|access_token|api[_-]?key|password|secret|token)[\"']\s*:\s*[\"'])[^\"']*([\"'])"
)
_AUTH_HEADER = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*")
_TELEGRAM_TOKEN_URL = re.compile(r"(?i)(https?://api\.telegram\.org/bot)[^/\s\"'<>]+")


def redact_sensitive_text(value: Any) -> str:
    """Redact known credential-bearing fields without changing ordinary context."""
    text = str(value)
    text = _QUERY_SECRET.sub(r"\1[REDACTED]", text)
    text = _JSON_SECRET.sub(r"\1[REDACTED]\2", text)
    text = _ASSIGN_SECRET.sub(r"\1[REDACTED]", text)
    text = _AUTH_HEADER.sub(r"\1 [REDACTED]", text)
    text = _TELEGRAM_TOKEN_URL.sub(r"\1[REDACTED]", text)
    return text


class SensitiveLogRedactionFilter(logging.Filter):
    """Scrub formatted messages and exception tracebacks before handlers emit them."""
    _cryptobot_sensitive_redaction = True

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = "[log message formatting failed]"
        record.msg = redact_sensitive_text(message)
        record.args = ()
        if record.exc_info:
            try:
                rendered = logging.Formatter().formatException(record.exc_info)
            except Exception:
                rendered = "[exception details suppressed]"
            record.exc_text = redact_sensitive_text(rendered)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact_sensitive_text(record.exc_text)
        return True


_FILTER = SensitiveLogRedactionFilter()


def install_sensitive_log_filter() -> SensitiveLogRedactionFilter:
    """Idempotently protect current root/child handlers and the Deribit logger."""
    root = logging.getLogger()
    if not any(getattr(item, "_cryptobot_sensitive_redaction", False) for item in root.filters):
        root.addFilter(_FILTER)
    handlers = list(root.handlers)
    for logger in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(logger, logging.Logger):
            handlers.extend(logger.handlers)
    last_resort = getattr(logging, "lastResort", None)
    if last_resort is not None:
        handlers.append(last_resort)
    seen: set[int] = set()
    for handler in handlers:
        if handler is None or id(handler) in seen:
            continue
        seen.add(id(handler))
        if not any(getattr(item, "_cryptobot_sensitive_redaction", False) for item in handler.filters):
            handler.addFilter(_FILTER)
    return _FILTER
