import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx
from google import genai
from google.genai import types
from pydantic import ValidationError

from app.config import Settings, get_settings
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketSentiment,
    TicketUrgency,
    TriageRequest,
)

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_API_VERSION = "2026-10-21"
DEFAULT_ANTHROPIC_MAX_TOKENS = 1024
DEFAULT_RETRY_DELAY_SECONDS = 0.2

SYSTEM_PROMPT = (
    "You are an expert B2B customer support triage engine. "
    "Analyze the incoming ticket and return a strict JSON object matching the provided schema. "
    "Evaluate business category, operational urgency, sender sentiment, concise summary, "
    "suggested internal team, confidence score between 0.0 and 1.0, and actionable next steps."
)


class LLMServiceError(Exception):
    pass


@dataclass(frozen=True)
class LLMResult:
    classification: LLMClassification
    llm_model: str
    latency_ms: int


@dataclass(frozen=True)
class _MockClassificationRule:
    keywords: tuple[str, ...]
    category: TicketCategory
    urgency: TicketUrgency
    sentiment: TicketSentiment
    summary_prefix: str
    suggested_team: str
    confidence_score: float
    action_items: tuple[str, ...]
    escalate_keywords: tuple[str, ...] = ()
    escalated_urgency: TicketUrgency | None = None
    escalated_sentiment: TicketSentiment | None = None


_MOCK_RULES: tuple[_MockClassificationRule, ...] = (
    _MockClassificationRule(
        keywords=(
            "fora do ar",
            "outage",
            "down",
            "parado",
            "parados",
            "urgente",
            "critical",
        ),
        category=TicketCategory.TECHNICAL_SUPPORT,
        urgency=TicketUrgency.CRITICAL,
        sentiment=TicketSentiment.FRUSTRATED,
        summary_prefix="Critical incident reported",
        suggested_team="Tier-3 Engineering / On-Call",
        confidence_score=0.95,
        action_items=(
            "Page on-call engineer immediately",
            "Inspect production logs for the affected tenant",
        ),
    ),
    _MockClassificationRule(
        keywords=(
            "fatura",
            "boleto",
            "nota fiscal",
            "cobranca",
            "cobrança",
            "invoice",
            "billing",
        ),
        category=TicketCategory.BILLING,
        urgency=TicketUrgency.MEDIUM,
        sentiment=TicketSentiment.NEUTRAL,
        summary_prefix="Billing inquiry",
        suggested_team="Finance & Billing",
        confidence_score=0.92,
        action_items=("Verify billing records and respond to customer",),
        escalate_keywords=("duplicidade", "cancel", "erro"),
        escalated_urgency=TicketUrgency.HIGH,
        escalated_sentiment=TicketSentiment.ANGRY,
    ),
    _MockClassificationRule(
        keywords=("login", "senha", "acesso", "sso", "password", "bloqueado", "mfa"),
        category=TicketCategory.ACCOUNT_ACCESS,
        urgency=TicketUrgency.HIGH,
        sentiment=TicketSentiment.FRUSTRATED,
        summary_prefix="Account access issue",
        suggested_team="Identity & Access",
        confidence_score=0.91,
        action_items=("Audit authentication logs and restore user access",),
    ),
    _MockClassificationRule(
        keywords=(
            "orcamento",
            "orçamento",
            "pricing",
            "demo",
            "cotacao",
            "cotação",
            "sales",
        ),
        category=TicketCategory.SALES_LEAD,
        urgency=TicketUrgency.MEDIUM,
        sentiment=TicketSentiment.POSITIVE,
        summary_prefix="Commercial inquiry",
        suggested_team="Enterprise Sales",
        confidence_score=0.90,
        action_items=("Schedule discovery call with account executive",),
    ),
    _MockClassificationRule(
        keywords=("feature", "sugestao", "sugestão", "melhoria", "roadmap", "integracao"),
        category=TicketCategory.FEATURE_REQUEST,
        urgency=TicketUrgency.LOW,
        sentiment=TicketSentiment.POSITIVE,
        summary_prefix="Product enhancement request",
        suggested_team="Product Management",
        confidence_score=0.88,
        action_items=("Log feedback in product backlog",),
    ),
)


def build_classification_prompt(request: TriageRequest) -> str:
    metadata_json = json.dumps(request.metadata, ensure_ascii=False, sort_keys=True)
    return (
        f"Source: {request.source}\n"
        f"Sender: {request.sender}\n"
        f"Subject: {request.subject}\n"
        f"Metadata: {metadata_json}\n"
        f"Message:\n{request.message}"
    )


def build_manual_triage_classification() -> LLMClassification:
    return LLMClassification(
        category=TicketCategory.OTHER,
        urgency=TicketUrgency.HIGH,
        sentiment=TicketSentiment.NEUTRAL,
        summary="Automated classification unavailable; ticket routed for manual triage.",
        suggested_team="Manual Triage",
        confidence_score=0.0,
        action_items=[
            "Review raw ticket content manually",
            "Assign appropriate category, urgency, and owner team",
        ],
    )


def build_strict_json_schema() -> dict[str, Any]:
    schema = LLMClassification.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = list(schema.get("properties", {}).keys())
    return schema


class BaseLLMProvider(ABC):
    def __init__(
        self,
        model: str,
        *,
        max_retries: int = 1,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    ) -> None:
        self._model = model
        self._max_retries = max(0, max_retries)
        self._retry_delay_seconds = max(0.0, retry_delay_seconds)

    @property
    def model_name(self) -> str:
        return self._model

    @staticmethod
    def _parse_classification_json(raw_text: str | None, provider_label: str) -> LLMClassification:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMServiceError(f"{provider_label} returned an empty classification response.")

        try:
            return LLMClassification.model_validate_json(raw_text)
        except (ValidationError, ValueError) as exc:
            raise LLMServiceError(
                f"{provider_label} returned an invalid classification payload: {exc}"
            ) from exc

    async def classify(self, request: TriageRequest) -> LLMResult:
        started_at = time.perf_counter()
        last_error: LLMServiceError | None = None

        for attempt in range(self._max_retries + 1):
            try:
                classification = await self._classify(request)
                elapsed_ms = max(0, int((time.perf_counter() - started_at) * 1000))
                return LLMResult(
                    classification=classification,
                    llm_model=self.model_name,
                    latency_ms=elapsed_ms,
                )
            except LLMServiceError as exc:
                last_error = exc
                if attempt < self._max_retries and self._retry_delay_seconds > 0:
                    await asyncio.sleep(self._retry_delay_seconds)

        assert last_error is not None
        raise last_error

    @abstractmethod
    async def _classify(self, request: TriageRequest) -> LLMClassification:
        raise NotImplementedError


class GeminiLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        *,
        max_retries: int = 1,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        client: genai.Client | None = None,
    ) -> None:
        if client is None and not api_key.strip():
            raise LLMServiceError("LLM_API_KEY is required when LLM_PROVIDER is set to gemini.")
        super().__init__(
            model=model,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )
        self._timeout_seconds = timeout_seconds
        self._client = client or genai.Client(api_key=api_key)

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=LLMClassification,
            http_options=types.HttpOptions(timeout=int(self._timeout_seconds * 1000)),
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model,
                contents=build_classification_prompt(request),
                config=config,
            )
        except Exception as exc:
            raise LLMServiceError(f"Gemini API request failed: {exc}") from exc

        return self._parse_classification_json(getattr(response, "text", None), "Gemini")


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str,
        timeout_seconds: float,
        api_key: str = "",
        base_url: str = "",
        *,
        max_retries: int = 1,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(
            model=model,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )
        self._timeout_seconds = timeout_seconds
        self._api_key = api_key.strip()
        self._base_url = (base_url.strip() or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self._http_client = http_client

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _build_payload(self, request: TriageRequest) -> dict[str, Any]:
        return {
            "model": self._model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_classification_prompt(request)},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "llm_classification",
                    "strict": True,
                    "schema": build_strict_json_schema(),
                },
            },
        }

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        endpoint = f"{self._base_url}/chat/completions"
        headers = self._build_headers()
        payload = self._build_payload(request)

        try:
            if self._http_client is not None:
                response = await self._http_client.post(endpoint, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    response = await client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            content = body["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMServiceError(f"OpenAI-compatible API request failed: {exc}") from exc

        return self._parse_classification_json(content, "OpenAI-compatible provider")


class AnthropicLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        base_url: str = "",
        *,
        max_retries: int = 1,
        retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not api_key.strip():
            raise LLMServiceError("LLM_API_KEY is required when LLM_PROVIDER is set to anthropic.")
        super().__init__(
            model=model,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds
        self._base_url = (base_url.strip() or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        self._http_client = http_client

    def _build_headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
        }

    def _build_payload(self, request: TriageRequest) -> dict[str, Any]:
        return {
            "model": self._model,
            "max_tokens": DEFAULT_ANTHROPIC_MAX_TOKENS,
            "temperature": 0.0,
            "system": SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": build_classification_prompt(request)},
            ],
            "output_config": {
                "format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "llm_classification",
                        "schema": build_strict_json_schema(),
                    },
                },
            },
        }

    @staticmethod
    def _extract_text(body: dict[str, Any]) -> str | None:
        blocks = body.get("content")
        if not isinstance(blocks, list):
            return None
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    return text
        return None

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        endpoint = f"{self._base_url}/messages"
        headers = self._build_headers()
        payload = self._build_payload(request)

        try:
            if self._http_client is not None:
                response = await self._http_client.post(endpoint, headers=headers, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                    response = await client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Unexpected Anthropic response body type.")
        except (httpx.HTTPError, TypeError, ValueError) as exc:
            raise LLMServiceError(f"Anthropic API request failed: {exc}") from exc

        return self._parse_classification_json(self._extract_text(body), "Anthropic")


class MockLLMProvider(BaseLLMProvider):
    def __init__(self, model: str = "mock") -> None:
        super().__init__(model=model, max_retries=0, retry_delay_seconds=0.0)

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        combined_text = f"{request.subject} {request.message}".lower()

        for rule in _MOCK_RULES:
            if any(keyword in combined_text for keyword in rule.keywords):
                escalated = bool(
                    rule.escalate_keywords
                    and any(term in combined_text for term in rule.escalate_keywords)
                )
                return LLMClassification(
                    category=rule.category,
                    urgency=(
                        rule.escalated_urgency
                        if escalated and rule.escalated_urgency is not None
                        else rule.urgency
                    ),
                    sentiment=(
                        rule.escalated_sentiment
                        if escalated and rule.escalated_sentiment is not None
                        else rule.sentiment
                    ),
                    summary=f"{rule.summary_prefix}: {request.subject}",
                    suggested_team=rule.suggested_team,
                    confidence_score=rule.confidence_score,
                    action_items=list(rule.action_items),
                )

        return LLMClassification(
            category=TicketCategory.OTHER,
            urgency=TicketUrgency.LOW,
            sentiment=TicketSentiment.NEUTRAL,
            summary=f"General inquiry: {request.subject}",
            suggested_team="Customer Support",
            confidence_score=0.80,
            action_items=["Review ticket and reply within standard SLA"],
        )


def get_llm_provider(settings: Settings | None = None) -> BaseLLMProvider:
    active_settings = settings or get_settings()

    if active_settings.llm_provider == "gemini":
        return GeminiLLMProvider(
            api_key=active_settings.llm_api_key,
            model=active_settings.llm_model,
            timeout_seconds=active_settings.llm_timeout_seconds,
            max_retries=active_settings.llm_max_retries,
        )

    if active_settings.llm_provider == "openai_compatible":
        return OpenAICompatibleLLMProvider(
            model=active_settings.llm_model,
            timeout_seconds=active_settings.llm_timeout_seconds,
            api_key=active_settings.llm_api_key,
            base_url=active_settings.llm_base_url,
            max_retries=active_settings.llm_max_retries,
        )

    if active_settings.llm_provider == "anthropic":
        return AnthropicLLMProvider(
            api_key=active_settings.llm_api_key,
            model=active_settings.llm_model,
            timeout_seconds=active_settings.llm_timeout_seconds,
            base_url=active_settings.llm_base_url,
            max_retries=active_settings.llm_max_retries,
        )

    if active_settings.llm_provider == "mock":
        return MockLLMProvider(model="mock")

    raise LLMServiceError(f"Unsupported LLM provider: {active_settings.llm_provider}")
