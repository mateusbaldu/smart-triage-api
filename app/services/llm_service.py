import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx
from google import genai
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


def build_classification_prompt(request: TriageRequest) -> str:
    metadata_json = json.dumps(request.metadata, ensure_ascii=False, sort_keys=True)
    return (
        f"{SYSTEM_PROMPT}\n\n"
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
    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    async def classify(self, request: TriageRequest) -> LLMResult:
        started_at = time.perf_counter()
        classification = await self._classify(request)
        elapsed_ms = max(0, int((time.perf_counter() - started_at) * 1000))
        return LLMResult(
            classification=classification,
            llm_model=self.model_name,
            latency_ms=elapsed_ms,
        )

    @abstractmethod
    async def _classify(self, request: TriageRequest) -> LLMClassification:
        raise NotImplementedError


class GeminiLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        client: genai.Client | None = None,
    ) -> None:
        if client is None and not api_key.strip():
            raise LLMServiceError("LLM_API_KEY is required when LLM_PROVIDER is set to gemini.")
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._client = client or genai.Client(api_key=api_key)

    @property
    def model_name(self) -> str:
        return self._model

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        try:
            interaction = await self._client.aio.interactions.create(
                model=self._model,
                input=build_classification_prompt(request),
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": LLMClassification.model_json_schema(),
                },
                timeout=self._timeout_seconds,
            )
        except Exception as exc:
            raise LLMServiceError(f"Gemini API request failed: {exc}") from exc

        output_text = getattr(interaction, "output_text", None)
        if not isinstance(output_text, str) or not output_text.strip():
            raise LLMServiceError("Gemini returned an empty classification response.")

        try:
            return LLMClassification.model_validate_json(output_text)
        except (ValidationError, ValueError) as exc:
            raise LLMServiceError(
                f"Gemini returned an invalid classification payload: {exc}"
            ) from exc


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    def __init__(
        self,
        model: str,
        timeout_seconds: float,
        api_key: str = "",
        base_url: str = "",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._api_key = api_key.strip()
        self._base_url = (base_url.strip() or DEFAULT_OPENAI_BASE_URL).rstrip("/")
        self._http_client = http_client

    @property
    def model_name(self) -> str:
        return self._model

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

        if not isinstance(content, str) or not content.strip():
            raise LLMServiceError("OpenAI-compatible provider returned an empty response.")

        try:
            return LLMClassification.model_validate_json(content)
        except (ValidationError, ValueError) as exc:
            raise LLMServiceError(
                f"OpenAI-compatible provider returned an invalid classification payload: {exc}"
            ) from exc


class MockLLMProvider(BaseLLMProvider):
    def __init__(self, model: str = "mock") -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    async def _classify(self, request: TriageRequest) -> LLMClassification:
        combined_text = f"{request.subject} {request.message}".lower()

        if any(
            keyword in combined_text
            for keyword in (
                "fora do ar",
                "outage",
                "down",
                "parado",
                "parados",
                "urgente",
                "critical",
            )
        ):
            return LLMClassification(
                category=TicketCategory.TECHNICAL_SUPPORT,
                urgency=TicketUrgency.CRITICAL,
                sentiment=TicketSentiment.FRUSTRATED,
                summary=f"Critical incident reported: {request.subject}",
                suggested_team="Tier-3 Engineering / On-Call",
                confidence_score=0.95,
                action_items=[
                    "Page on-call engineer immediately",
                    "Inspect production logs for the affected tenant",
                ],
            )

        if any(
            keyword in combined_text
            for keyword in (
                "fatura",
                "boleto",
                "nota fiscal",
                "cobranca",
                "cobrança",
                "invoice",
                "billing",
            )
        ):
            is_urgent = any(term in combined_text for term in ("duplicidade", "cancel", "erro"))
            return LLMClassification(
                category=TicketCategory.BILLING,
                urgency=TicketUrgency.HIGH if is_urgent else TicketUrgency.MEDIUM,
                sentiment=TicketSentiment.ANGRY if is_urgent else TicketSentiment.NEUTRAL,
                summary=f"Billing inquiry: {request.subject}",
                suggested_team="Finance & Billing",
                confidence_score=0.92,
                action_items=["Verify billing records and respond to customer"],
            )

        if any(
            keyword in combined_text
            for keyword in ("login", "senha", "acesso", "sso", "password", "bloqueado", "mfa")
        ):
            return LLMClassification(
                category=TicketCategory.ACCOUNT_ACCESS,
                urgency=TicketUrgency.HIGH,
                sentiment=TicketSentiment.FRUSTRATED,
                summary=f"Account access issue: {request.subject}",
                suggested_team="Identity & Access",
                confidence_score=0.91,
                action_items=["Audit authentication logs and restore user access"],
            )

        if any(
            keyword in combined_text
            for keyword in (
                "orcamento",
                "orçamento",
                "pricing",
                "demo",
                "cotacao",
                "cotação",
                "sales",
            )
        ):
            return LLMClassification(
                category=TicketCategory.SALES_LEAD,
                urgency=TicketUrgency.MEDIUM,
                sentiment=TicketSentiment.POSITIVE,
                summary=f"Commercial inquiry: {request.subject}",
                suggested_team="Enterprise Sales",
                confidence_score=0.90,
                action_items=["Schedule discovery call with account executive"],
            )

        if any(
            keyword in combined_text
            for keyword in ("feature", "sugestao", "sugestão", "melhoria", "roadmap", "integracao")
        ):
            return LLMClassification(
                category=TicketCategory.FEATURE_REQUEST,
                urgency=TicketUrgency.LOW,
                sentiment=TicketSentiment.POSITIVE,
                summary=f"Product enhancement request: {request.subject}",
                suggested_team="Product Management",
                confidence_score=0.88,
                action_items=["Log feedback in product backlog"],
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
        )

    if active_settings.llm_provider == "openai_compatible":
        return OpenAICompatibleLLMProvider(
            model=active_settings.llm_model,
            timeout_seconds=active_settings.llm_timeout_seconds,
            api_key=active_settings.llm_api_key,
            base_url=active_settings.llm_base_url,
        )

    if active_settings.llm_provider == "mock":
        return MockLLMProvider(model="mock")

    raise LLMServiceError(f"Unsupported LLM provider: {active_settings.llm_provider}")
