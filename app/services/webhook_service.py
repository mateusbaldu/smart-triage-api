import asyncio
import html
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import httpx

from app.config import Settings, get_settings
from app.schemas.ticket import LLMClassification, TicketStatus, TicketUrgency

DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 3.0
DEFAULT_WEBHOOK_MAX_RETRIES = 2
DEFAULT_WEBHOOK_RETRY_DELAY_SECONDS = 0.2
TELEGRAM_API_BASE_URL = "https://api.telegram.org"
SLACK_HEADER_MAX_LENGTH = 150

ALERT_ELIGIBLE_URGENCIES = frozenset({TicketUrgency.HIGH, TicketUrgency.CRITICAL})

DISCORD_URGENCY_COLORS: dict[TicketUrgency, int] = {
    TicketUrgency.CRITICAL: 0xDC2626,
    TicketUrgency.HIGH: 0xF97316,
    TicketUrgency.MEDIUM: 0xEAB308,
    TicketUrgency.LOW: 0x22C55E,
}

logger = logging.getLogger(__name__)


def should_trigger_alert(urgency: TicketUrgency) -> bool:
    return urgency in ALERT_ELIGIBLE_URGENCIES


@dataclass(frozen=True)
class AlertPayload:
    ticket_id: UUID | str
    source: str
    sender: str
    subject: str
    classification: LLMClassification
    status: TicketStatus = TicketStatus.CLASSIFIED
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_eligible(self) -> bool:
        return should_trigger_alert(self.classification.urgency)


def _truncate_text(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3].rstrip()}..."


def _format_context_metadata(alert: AlertPayload) -> str:
    parts = [f"Ticket ID: {alert.ticket_id}", f"Status: {alert.status}"]
    company_id = alert.metadata.get("company_id")
    if company_id:
        parts.append(f"Company: {company_id}")
    plan = alert.metadata.get("plan")
    if plan:
        parts.append(f"Plan: {plan}")
    return " | ".join(parts)


def format_slack_block_kit_payload(alert: AlertPayload) -> dict[str, Any]:
    classification = alert.classification
    headline = f"[{classification.urgency}] {alert.subject}"
    blocks: list[dict[str, Any]] = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": _truncate_text(headline, SLACK_HEADER_MAX_LENGTH),
            },
        },
        {
            "type": "section",
            "fields": [
                {"type": "mrkdwn", "text": f"*Sender:*\n{alert.sender}"},
                {"type": "mrkdwn", "text": f"*Source:*\n{alert.source}"},
                {"type": "mrkdwn", "text": f"*Category:*\n{classification.category}"},
                {"type": "mrkdwn", "text": f"*Urgency:*\n{classification.urgency}"},
                {"type": "mrkdwn", "text": f"*Suggested Team:*\n{classification.suggested_team}"},
                {
                    "type": "mrkdwn",
                    "text": f"*Confidence:*\n{classification.confidence_score:.2f}",
                },
            ],
        },
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": f"*Summary:*\n{classification.summary}",
            },
        },
    ]

    if classification.action_items:
        items_text = "\n".join(f"- {item}" for item in classification.action_items)
        blocks.append(
            {
                "type": "section",
                "text": {
                    "type": "mrkdwn",
                    "text": f"*Action Items:*\n{items_text}",
                },
            }
        )

    blocks.append(
        {
            "type": "context",
            "elements": [
                {
                    "type": "mrkdwn",
                    "text": _format_context_metadata(alert),
                }
            ],
        }
    )

    return {
        "text": headline,
        "blocks": blocks,
    }


def format_discord_embed_payload(alert: AlertPayload) -> dict[str, Any]:
    classification = alert.classification
    headline = f"[{classification.urgency}] {alert.subject}"
    fields: list[dict[str, Any]] = [
        {"name": "Sender", "value": alert.sender, "inline": True},
        {"name": "Source", "value": alert.source, "inline": True},
        {"name": "Category", "value": str(classification.category), "inline": True},
        {"name": "Urgency", "value": str(classification.urgency), "inline": True},
        {"name": "Suggested Team", "value": classification.suggested_team, "inline": True},
        {"name": "Confidence", "value": f"{classification.confidence_score:.2f}", "inline": True},
    ]

    if classification.action_items:
        fields.append(
            {
                "name": "Action Items",
                "value": "\n".join(f"- {item}" for item in classification.action_items),
                "inline": False,
            }
        )

    return {
        "content": headline,
        "embeds": [
            {
                "title": alert.subject,
                "description": classification.summary,
                "color": DISCORD_URGENCY_COLORS[classification.urgency],
                "fields": fields,
                "footer": {"text": _format_context_metadata(alert)},
            }
        ],
    }


def format_telegram_payload(alert: AlertPayload, chat_id: str) -> dict[str, Any]:
    classification = alert.classification
    lines = [
        f"<b>[{html.escape(str(classification.urgency))}] {html.escape(alert.subject)}</b>",
        "",
        f"<b>Sender:</b> {html.escape(alert.sender)}",
        f"<b>Source:</b> {html.escape(alert.source)}",
        f"<b>Category:</b> {html.escape(str(classification.category))}",
        f"<b>Suggested Team:</b> {html.escape(classification.suggested_team)}",
        f"<b>Confidence:</b> {classification.confidence_score:.2f}",
        "",
        f"<b>Summary:</b> {html.escape(classification.summary)}",
    ]

    if classification.action_items:
        lines.append("")
        lines.append("<b>Action Items:</b>")
        lines.extend(f"- {html.escape(item)}" for item in classification.action_items)

    lines.append("")
    lines.append(f"<i>{html.escape(_format_context_metadata(alert))}</i>")

    return {
        "chat_id": chat_id,
        "parse_mode": "HTML",
        "text": "\n".join(lines),
    }


class BaseAlertProvider(ABC):
    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_WEBHOOK_MAX_RETRIES,
        retry_delay_seconds: float = DEFAULT_WEBHOOK_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_retries = max(0, max_retries)
        self._retry_delay_seconds = max(0.0, retry_delay_seconds)
        self._http_client = http_client

    @abstractmethod
    def _build_target_and_payload(self, alert: AlertPayload) -> tuple[str, dict[str, Any]] | None:
        raise NotImplementedError

    async def _post_json(self, endpoint_url: str, payload: dict[str, Any]) -> httpx.Response:
        if self._http_client is not None:
            return await self._http_client.post(endpoint_url, json=payload)

        async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
            return await client.post(endpoint_url, json=payload)

    async def send_alert(self, alert: AlertPayload) -> bool:
        if not alert.is_eligible:
            return False

        target = self._build_target_and_payload(alert)
        if target is None:
            logger.warning(
                "Alert provider %s is not configured; skipping alert for ticket %s.",
                self.__class__.__name__,
                alert.ticket_id,
            )
            return False

        endpoint_url, payload = target

        for attempt in range(self._max_retries + 1):
            try:
                response = await self._post_json(endpoint_url, payload)
            except httpx.HTTPError as exc:
                logger.warning(
                    "Alert request failed for ticket %s via %s (attempt %d/%d): %s",
                    alert.ticket_id,
                    self.__class__.__name__,
                    attempt + 1,
                    self._max_retries + 1,
                    exc,
                )
                if attempt < self._max_retries and self._retry_delay_seconds > 0:
                    await asyncio.sleep(self._retry_delay_seconds)
                continue

            if 200 <= response.status_code < 300:
                return True

            logger.warning(
                "Alert request returned HTTP %d for ticket %s via %s (attempt %d/%d).",
                response.status_code,
                alert.ticket_id,
                self.__class__.__name__,
                attempt + 1,
                self._max_retries + 1,
            )

            if response.status_code >= 500 or response.status_code == 429:
                if attempt < self._max_retries and self._retry_delay_seconds > 0:
                    await asyncio.sleep(self._retry_delay_seconds)
                continue

            return False

        return False


class SlackAlertProvider(BaseAlertProvider):
    def __init__(
        self,
        webhook_url: str,
        *,
        timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_WEBHOOK_MAX_RETRIES,
        retry_delay_seconds: float = DEFAULT_WEBHOOK_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            http_client=http_client,
        )
        self._webhook_url = webhook_url

    def _build_target_and_payload(self, alert: AlertPayload) -> tuple[str, dict[str, Any]] | None:
        endpoint_url = self._webhook_url.strip()
        if not endpoint_url:
            return None
        return endpoint_url, format_slack_block_kit_payload(alert)


class DiscordAlertProvider(BaseAlertProvider):
    def __init__(
        self,
        webhook_url: str,
        *,
        timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_WEBHOOK_MAX_RETRIES,
        retry_delay_seconds: float = DEFAULT_WEBHOOK_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            http_client=http_client,
        )
        self._webhook_url = webhook_url

    def _build_target_and_payload(self, alert: AlertPayload) -> tuple[str, dict[str, Any]] | None:
        endpoint_url = self._webhook_url.strip()
        if not endpoint_url:
            return None
        return endpoint_url, format_discord_embed_payload(alert)


class TelegramAlertProvider(BaseAlertProvider):
    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        *,
        api_base_url: str = TELEGRAM_API_BASE_URL,
        timeout_seconds: float = DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_WEBHOOK_MAX_RETRIES,
        retry_delay_seconds: float = DEFAULT_WEBHOOK_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            http_client=http_client,
        )
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._api_base_url = api_base_url.rstrip("/")

    def _build_target_and_payload(self, alert: AlertPayload) -> tuple[str, dict[str, Any]] | None:
        token = self._bot_token.strip()
        chat_id = self._chat_id.strip()
        if not token or not chat_id:
            return None
        endpoint_url = f"{self._api_base_url}/bot{token}/sendMessage"
        return endpoint_url, format_telegram_payload(alert, chat_id)


def get_alert_provider(settings: Settings | None = None) -> BaseAlertProvider:
    active_settings = settings or get_settings()

    if active_settings.alert_provider == "slack":
        return SlackAlertProvider(webhook_url=active_settings.alert_webhook_url)

    if active_settings.alert_provider == "discord":
        return DiscordAlertProvider(webhook_url=active_settings.alert_webhook_url)

    if active_settings.alert_provider == "telegram":
        return TelegramAlertProvider(
            bot_token=active_settings.telegram_bot_token,
            chat_id=active_settings.telegram_chat_id,
        )

    raise ValueError(f"Unsupported alert provider: {active_settings.alert_provider}")
