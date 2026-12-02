from __future__ import annotations

import io
import logging
from types import SimpleNamespace

import pytest
import requests

from sensitive_log_redaction import (
    SensitiveLogRedactionFilter,
    install_sensitive_log_filter,
    redact_sensitive_text,
)


def test_redacts_deribit_secret_query_values_but_preserves_nonsecret_context():
    text = (
        "GET https://test.deribit.com/api/v2/public/auth?grant_type=client_credentials"
        "&client_id=public-client-id&client_secret=unit-secret-value&scope=trade%3Aread"
    )
    result = redact_sensitive_text(text)
    assert "unit-secret-value" not in result
    assert "client_secret=[REDACTED]" in result
    assert "test.deribit.com" in result
    assert "grant_type=client_credentials" in result
    assert "client_id=public-client-id" in result


def test_redacts_json_assignments_bearer_tokens_and_telegram_path_tokens():
    text = (
        '{"client_secret":"json-secret","refresh_token":"refresh-secret"} '
        'Authorization: Bearer bearer-secret '
        'https://api.telegram.org/bottelegram-secret/sendMessage'
    )
    result = redact_sensitive_text(text)
    for secret in ("json-secret", "refresh-secret", "bearer-secret", "telegram-secret"):
        assert secret not in result
    assert "client_secret\":\"[REDACTED]" in result
    assert "Bearer [REDACTED]" in result
    assert "https://api.telegram.org/bot[REDACTED]/sendMessage" in result


def test_logging_filter_scrubs_message_arguments_and_exception_traceback():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(SensitiveLogRedactionFilter())
    logger = logging.getLogger("cryptobot.security.redaction.test")
    old_handlers = list(logger.handlers)
    old_propagate = logger.propagate
    old_level = logger.level
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.ERROR)
    url = "https://test.deribit.com/api/v2/public/auth?client_secret=exception-secret"
    try:
        logger.error("transport failed at %s", url)
        try:
            raise requests.ConnectionError("connection failed for " + url)
        except requests.RequestException:
            logger.exception("Deribit request exception")
    finally:
        logger.handlers = old_handlers
        logger.propagate = old_propagate
        logger.setLevel(old_level)
        handler.close()
    output = stream.getvalue()
    assert "exception-secret" not in output
    assert "client_secret=[REDACTED]" in output
    assert "test.deribit.com" in output


def test_install_filter_is_idempotent_and_returns_shared_filter():
    first = install_sensitive_log_filter()
    second = install_sensitive_log_filter()
    assert first is second
    assert sum(bool(getattr(item, "_cryptobot_sensitive_redaction", False)) for item in logging.getLogger().filters) <= 1


def test_deribit_transport_exception_never_echoes_prepared_url():
    from deribit_client import DeribitClient, DeribitTransportError

    class FakeSession:
        def prepare_request(self, request):
            return SimpleNamespace(url=request.url, method=request.method)

        def send(self, prepared, timeout):
            raise requests.ConnectionError(
                "connection error for " + prepared.url
            )

    client = DeribitClient.__new__(DeribitClient)
    client.base = "https://test.deribit.com/api/v2"
    client.session = FakeSession()
    with pytest.raises(DeribitTransportError) as caught:
        client._rpc_transport(
            "/public/auth",
            {"grant_type": "client_credentials", "client_secret": "transport-secret"},
        )
    assert "transport-secret" not in str(caught.value)
    assert "test.deribit.com" not in str(caught.value)
