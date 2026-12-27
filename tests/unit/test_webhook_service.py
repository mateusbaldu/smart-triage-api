import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.config import Settings
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketSentiment,
    TicketStatus,
    TicketUrgency,
)
from app.services.webhook_service import (
    DISCORD_URGENCY_COLORS,
    SLACK_HEADER_MAX_LENGTH,
    AlertPayload,
    DiscordAlertProvider,
    SlackAlertProvider,
    TelegramAlertProvider,
    format_discord_embed_payload,
    format_slack_block_kit_payload,
    format_telegram_payload,
    get_alert_provider,
    should_trigger_alert,
)


def _make_alert(
    *,
    urgency: TicketUrgency = TicketUrgency.CRITICAL,
    subject: str = "Sistema de faturamento fora do ar",
    action_items: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AlertPayload:
    return AlertPayload(
        ticket_id="ticket-123",
        source="support_form",
        sender="carlos.silva@empresa.com.br",
        subject=subject,
        classification=LLMClassification(
            category=TicketCategory.TECHNICAL_SUPPORT,
            urgency=urgency,
            sentiment=TicketSentiment.FRUSTRATED,
            summary="Cliente sem emissão de NF-e desde as 09h.",
            suggested_team="Tier-3 Engineering / On-Call",
            confidence_score=0.97,
            action_items=(
                action_items
                if action_items is not None
                else ["Acionar engenheiro de plantão", "Verificar logs do tenant"]
            ),
        ),
        status=TicketStatus.CLASSIFIED,
        metadata=(
            metadata if metadata is not None else {"company_id": "comp_987", "plan": "enterprise"}
        ),
    )


@pytest.mark.parametrize(
    ("urgency", "expected"),
    [
        (TicketUrgency.LOW, False),
        (TicketUrgency.MEDIUM, False),
        (TicketUrgency.HIGH, True),
        (TicketUrgency.CRITICAL, True),
    ],
)
def test_should_trigger_alert_matches_urgency_threshold(
    urgency: TicketUrgency,
    expected: bool,
) -> None:
    assert should_trigger_alert(urgency) is expected


def test_format_slack_block_kit_payload_includes_blocks_and_metadata() -> None:
    alert = _make_alert()

    payload = format_slack_block_kit_payload(alert)

    assert payload["text"] == "[CRITICAL] Sistema de faturamento fora do ar"
    blocks = payload["blocks"]
    assert blocks[0]["type"] == "header"
    assert blocks[1]["type"] == "section"
    assert len(blocks[1]["fields"]) == 6
    assert blocks[2]["text"]["text"] == "*Summary:*\nCliente sem emissão de NF-e desde as 09h."
    assert "- Acionar engenheiro de plantão" in blocks[3]["text"]["text"]
    assert "Company: comp_987" in blocks[4]["elements"][0]["text"]
    assert "Plan: enterprise" in blocks[4]["elements"][0]["text"]


def test_format_slack_block_kit_payload_without_optional_fields_and_truncates_header() -> None:
    long_subject = "A" * 200
    alert = _make_alert(subject=long_subject, action_items=[], metadata={})

    payload = format_slack_block_kit_payload(alert)
    blocks = payload["blocks"]
    header_text = blocks[0]["text"]["text"]

    assert len(header_text) == SLACK_HEADER_MAX_LENGTH
    assert header_text.endswith("...")
    assert len(blocks) == 4
    assert blocks[3]["type"] == "context"
    assert "Company:" not in blocks[3]["elements"][0]["text"]


def test_format_discord_embed_payload_supports_colors_and_optional_action_items() -> None:
    critical_payload = format_discord_embed_payload(_make_alert(urgency=TicketUrgency.CRITICAL))
    high_payload = format_discord_embed_payload(
        _make_alert(urgency=TicketUrgency.HIGH, action_items=[])
    )

    critical_embed = critical_payload["embeds"][0]
    high_embed = high_payload["embeds"][0]

    assert critical_embed["color"] == DISCORD_URGENCY_COLORS[TicketUrgency.CRITICAL]
    assert high_embed["color"] == DISCORD_URGENCY_COLORS[TicketUrgency.HIGH]
    assert any(field["name"] == "Action Items" for field in critical_embed["fields"])
    assert not any(field["name"] == "Action Items" for field in high_embed["fields"])
    assert "Ticket ID: ticket-123" in critical_embed["footer"]["text"]


def test_format_telegram_payload_escapes_html_and_handles_optional_action_items() -> None:
    alert = _make_alert(
        subject="Falha <script>alert(1)</script> & erro",
        action_items=["Verificar <tag>"],
    )
    payload = format_telegram_payload(alert, chat_id="-100123456")

    assert payload["chat_id"] == "-100123456"
    assert payload["parse_mode"] == "HTML"
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; erro" in payload["text"]
    assert "Verificar &lt;tag&gt;" in payload["text"]

    no_items_payload = format_telegram_payload(_make_alert(action_items=[]), chat_id="-100123456")
    assert "Action Items:" not in no_items_payload["text"]


@pytest.mark.parametrize("urgency", [TicketUrgency.LOW, TicketUrgency.MEDIUM])
async def test_send_alert_skips_ineligible_urgency_without_http_call(
    urgency: TicketUrgency,
) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider("https://example.com/hook", http_client=client)
        delivered = await provider.send_alert(_make_alert(urgency=urgency))

    assert delivered is False
    assert calls == 0


async def test_slack_provider_returns_false_when_webhook_url_is_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = SlackAlertProvider("   ")

    with caplog.at_level(logging.WARNING):
        delivered = await provider.send_alert(_make_alert())

    assert delivered is False
    assert "not configured" in caplog.text


async def test_slack_provider_sends_block_kit_json_and_returns_true() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, text="ok")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider("https://hooks.slack.example/test", http_client=client)
        delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    assert captured["url"] == "https://hooks.slack.example/test"
    assert captured["json"]["blocks"][0]["type"] == "header"


async def test_slack_provider_creates_default_async_client_when_not_injected() -> None:
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=httpx.Response(200))
    mock_context = MagicMock()
    mock_context.__aenter__ = AsyncMock(return_value=mock_client)
    mock_context.__aexit__ = AsyncMock(return_value=None)

    provider = SlackAlertProvider("https://hooks.slack.example/default", timeout_seconds=3.0)

    with patch("app.services.webhook_service.httpx.AsyncClient", return_value=mock_context) as cls:
        delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    cls.assert_called_once_with(timeout=3.0)
    mock_client.post.assert_awaited_once()


@pytest.mark.parametrize("retry_status", [503, 429])
async def test_slack_provider_retries_on_retryable_status_and_recovers(retry_status: int) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(retry_status)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider(
            "https://hooks.slack.example/retry",
            max_retries=2,
            retry_delay_seconds=0.1,
            http_client=client,
        )
        with patch("app.services.webhook_service.asyncio.sleep", new=AsyncMock()) as sleep_mock:
            delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    assert attempts == 2
    sleep_mock.assert_awaited_once_with(0.1)


async def test_slack_provider_returns_false_after_exhausting_5xx_retries() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider(
            "https://hooks.slack.example/fail",
            max_retries=2,
            retry_delay_seconds=0.0,
            http_client=client,
        )
        delivered = await provider.send_alert(_make_alert())

    assert delivered is False
    assert attempts == 3


async def test_slack_provider_retries_on_http_error_and_recovers() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ReadTimeout("timeout", request=request)
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider(
            "https://hooks.slack.example/timeout",
            max_retries=2,
            retry_delay_seconds=0.05,
            http_client=client,
        )
        with patch("app.services.webhook_service.asyncio.sleep", new=AsyncMock()) as sleep_mock:
            delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    assert attempts == 2
    sleep_mock.assert_awaited_once_with(0.05)


async def test_slack_provider_returns_false_after_exhausting_http_error_retries() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider(
            "https://hooks.slack.example/down",
            max_retries=2,
            retry_delay_seconds=0.0,
            http_client=client,
        )
        delivered = await provider.send_alert(_make_alert())

    assert delivered is False
    assert attempts == 3


@pytest.mark.parametrize("status_code", [400, 404])
async def test_slack_provider_does_not_retry_non_retryable_4xx(status_code: int) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = SlackAlertProvider(
            "https://hooks.slack.example/bad",
            max_retries=2,
            retry_delay_seconds=0.0,
            http_client=client,
        )
        delivered = await provider.send_alert(_make_alert())

    assert delivered is False
    assert attempts == 1


async def test_discord_provider_validates_url_and_delivers_embed() -> None:
    unconfigured = DiscordAlertProvider("")
    assert await unconfigured.send_alert(_make_alert()) is False

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(204)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = DiscordAlertProvider("https://discord.example/webhook", http_client=client)
        delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    assert captured["url"] == "https://discord.example/webhook"
    assert captured["json"]["embeds"][0]["title"] == "Sistema de faturamento fora do ar"


async def test_telegram_provider_validates_config_and_posts_to_send_message() -> None:
    missing_token = TelegramAlertProvider("", "123")
    missing_chat = TelegramAlertProvider("bot-token", "")
    assert await missing_token.send_alert(_make_alert()) is False
    assert await missing_chat.send_alert(_make_alert()) is False

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = TelegramAlertProvider(
            bot_token="secret-token",
            chat_id="-100999",
            api_base_url="https://telegram.example/",
            http_client=client,
        )
        delivered = await provider.send_alert(_make_alert())

    assert delivered is True
    assert captured["url"] == "https://telegram.example/botsecret-token/sendMessage"
    assert captured["json"]["chat_id"] == "-100999"
    assert captured["json"]["parse_mode"] == "HTML"


def test_get_alert_provider_factory_dispatches_and_rejects_unknown() -> None:
    slack_settings = Settings(
        _env_file=None,
        alert_provider="slack",
        alert_webhook_url="https://hooks.slack.example/1",
    )
    discord_settings = Settings(
        _env_file=None,
        alert_provider="discord",
        alert_webhook_url="https://discord.example/1",
    )
    telegram_settings = Settings(
        _env_file=None,
        alert_provider="telegram",
        telegram_bot_token="tok",
        telegram_chat_id="99",
    )

    assert isinstance(get_alert_provider(slack_settings), SlackAlertProvider)
    assert isinstance(get_alert_provider(discord_settings), DiscordAlertProvider)
    assert isinstance(get_alert_provider(telegram_settings), TelegramAlertProvider)

    with patch("app.services.webhook_service.get_settings", return_value=slack_settings):
        assert isinstance(get_alert_provider(), SlackAlertProvider)

    invalid_settings = slack_settings.model_copy(update={"alert_provider": "pagerduty"})
    with pytest.raises(ValueError, match="Unsupported alert provider: pagerduty"):
        get_alert_provider(invalid_settings)
