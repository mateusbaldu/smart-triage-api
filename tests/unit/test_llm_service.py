from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import httpx
import pytest

from app.config import Settings
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketSentiment,
    TicketUrgency,
    TriageRequest,
)
from app.services.llm_service import (
    DEFAULT_OPENAI_BASE_URL,
    GeminiLLMProvider,
    LLMServiceError,
    MockLLMProvider,
    OpenAICompatibleLLMProvider,
    build_manual_triage_classification,
    get_llm_provider,
)


def build_request(
    subject: str = "Sistema fora do ar",
    message: str = "Nao conseguimos emitir notas fiscais desde as 09h.",
) -> TriageRequest:
    return TriageRequest(
        source="support_form",
        sender="carlos@empresa.com",
        subject=subject,
        message=message,
        metadata={"company_id": "comp_123", "plan": "enterprise"},
    )


def build_valid_classification_json() -> str:
    return LLMClassification(
        category=TicketCategory.TECHNICAL_SUPPORT,
        urgency=TicketUrgency.CRITICAL,
        sentiment=TicketSentiment.FRUSTRATED,
        summary="Tenant blocked from issuing invoices.",
        suggested_team="Tier-3 Engineering",
        confidence_score=0.97,
        action_items=["Page on-call engineer"],
    ).model_dump_json()


def test_get_llm_provider_factory_returns_expected_instances() -> None:
    mock_provider = get_llm_provider(Settings(_env_file=None, llm_provider="mock"))
    assert isinstance(mock_provider, MockLLMProvider)
    assert mock_provider.model_name == "mock"

    gemini_provider = get_llm_provider(
        Settings(
            _env_file=None,
            llm_provider="gemini",
            llm_model="gemini-2.5-flash",
            llm_api_key="test-gemini-key",
        )
    )
    assert isinstance(gemini_provider, GeminiLLMProvider)
    assert gemini_provider.model_name == "gemini-2.5-flash"

    openai_provider = get_llm_provider(
        Settings(
            _env_file=None,
            llm_provider="openai_compatible",
            llm_model="qwen2.5:7b",
            llm_base_url="http://localhost:11434/v1",
        )
    )
    assert isinstance(openai_provider, OpenAICompatibleLLMProvider)
    assert openai_provider.model_name == "qwen2.5:7b"


def test_get_llm_provider_rejects_unsupported_provider() -> None:
    fake_settings = SimpleNamespace(llm_provider="unknown")

    with pytest.raises(LLMServiceError, match="Unsupported LLM provider"):
        get_llm_provider(cast(Settings, fake_settings))


def test_build_manual_triage_classification_defaults() -> None:
    fallback = build_manual_triage_classification()

    assert fallback.category is TicketCategory.OTHER
    assert fallback.urgency is TicketUrgency.HIGH
    assert fallback.sentiment is TicketSentiment.NEUTRAL
    assert fallback.confidence_score == 0.0
    assert fallback.suggested_team == "Manual Triage"
    assert len(fallback.action_items) >= 1


def test_gemini_provider_requires_api_key_when_no_client_injected() -> None:
    with pytest.raises(LLMServiceError, match="LLM_API_KEY is required"):
        GeminiLLMProvider(api_key="   ", model="gemini-2.5-flash", timeout_seconds=10.0)


@pytest.mark.asyncio
async def test_gemini_provider_success() -> None:
    create_mock = AsyncMock(
        return_value=SimpleNamespace(output_text=build_valid_classification_json())
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(interactions=SimpleNamespace(create=create_mock))
    )
    provider = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        timeout_seconds=12.0,
        client=fake_client,
    )

    result = await provider.classify(build_request())

    assert result.llm_model == "gemini-2.5-flash"
    assert result.latency_ms >= 0
    assert result.classification.category is TicketCategory.TECHNICAL_SUPPORT
    assert result.classification.urgency is TicketUrgency.CRITICAL
    create_mock.assert_awaited_once()
    call_kwargs = create_mock.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["timeout"] == 12.0
    assert call_kwargs["response_format"]["mime_type"] == "application/json"


@pytest.mark.asyncio
async def test_gemini_provider_handles_sdk_empty_and_invalid_json_errors() -> None:
    failing_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(
                create=AsyncMock(side_effect=RuntimeError("quota exceeded"))
            )
        )
    )
    failing_provider = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        timeout_seconds=5.0,
        client=failing_client,
    )
    with pytest.raises(LLMServiceError, match="Gemini API request failed"):
        await failing_provider.classify(build_request())

    empty_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(
                create=AsyncMock(return_value=SimpleNamespace(output_text=""))
            )
        )
    )
    empty_provider = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        timeout_seconds=5.0,
        client=empty_client,
    )
    with pytest.raises(LLMServiceError, match="empty classification response"):
        await empty_provider.classify(build_request())

    invalid_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(
                create=AsyncMock(return_value=SimpleNamespace(output_text='{"bad": true}'))
            )
        )
    )
    invalid_provider = GeminiLLMProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        timeout_seconds=5.0,
        client=invalid_client,
    )
    with pytest.raises(LLMServiceError, match="invalid classification payload"):
        await invalid_provider.classify(build_request())


@pytest.mark.asyncio
async def test_openai_compatible_provider_success_with_custom_ollama_url_and_default_url() -> None:
    captured_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": build_valid_classification_json()}}]},
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ollama_provider = OpenAICompatibleLLMProvider(
            model="qwen2.5:7b",
            timeout_seconds=10.0,
            api_key="",
            base_url="http://localhost:11434/v1/",
            http_client=client,
        )
        ollama_result = await ollama_provider.classify(build_request())

        openai_provider = OpenAICompatibleLLMProvider(
            model="gpt-4o-mini",
            timeout_seconds=10.0,
            api_key="sk-test-token",
            base_url="",
            http_client=client,
        )
        openai_result = await openai_provider.classify(build_request())

    assert ollama_result.llm_model == "qwen2.5:7b"
    assert ollama_result.classification.urgency is TicketUrgency.CRITICAL
    assert str(captured_requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert "authorization" not in captured_requests[0].headers
    strict_schema = captured_requests[0].read().decode("utf-8")
    assert (
        '"additionalProperties":false' in strict_schema
        or '"additionalProperties": false' in strict_schema
    )

    assert openai_result.llm_model == "gpt-4o-mini"
    assert str(captured_requests[1].url) == f"{DEFAULT_OPENAI_BASE_URL}/chat/completions"
    assert captured_requests[1].headers["authorization"] == "Bearer sk-test-token"


@pytest.mark.asyncio
async def test_openai_compatible_provider_handles_http_empty_and_invalid_payload_errors() -> None:
    error_transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code=503, json={"error": "overloaded"})
    )
    async with httpx.AsyncClient(transport=error_transport) as client:
        provider = OpenAICompatibleLLMProvider(
            model="gpt-4o-mini",
            timeout_seconds=5.0,
            api_key="sk-test",
            http_client=client,
        )
        with pytest.raises(LLMServiceError, match="OpenAI-compatible API request failed"):
            await provider.classify(build_request())

    empty_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "   "}}]},
        )
    )
    async with httpx.AsyncClient(transport=empty_transport) as client:
        provider = OpenAICompatibleLLMProvider(
            model="gpt-4o-mini",
            timeout_seconds=5.0,
            api_key="sk-test",
            http_client=client,
        )
        with pytest.raises(LLMServiceError, match="empty response"):
            await provider.classify(build_request())

    invalid_transport = httpx.MockTransport(
        lambda request: httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": '{"invalid": 123}'}}]},
        )
    )
    async with httpx.AsyncClient(transport=invalid_transport) as client:
        provider = OpenAICompatibleLLMProvider(
            model="gpt-4o-mini",
            timeout_seconds=5.0,
            api_key="sk-test",
            http_client=client,
        )
        with pytest.raises(LLMServiceError, match="invalid classification payload"):
            await provider.classify(build_request())


@pytest.mark.asyncio
async def test_openai_compatible_provider_creates_internal_client_when_none_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": build_valid_classification_json()}}]},
        )

    original_async_client = httpx.AsyncClient

    def patched_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        return original_async_client(transport=httpx.MockTransport(handler))

    monkeypatch.setattr("app.services.llm_service.httpx.AsyncClient", patched_client)

    provider = OpenAICompatibleLLMProvider(
        model="gpt-4o-mini",
        timeout_seconds=5.0,
        api_key="sk-test",
    )
    result = await provider.classify(build_request())
    assert result.classification.category is TicketCategory.TECHNICAL_SUPPORT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("subject", "message", "expected_category", "expected_urgency", "expected_sentiment"),
    [
        (
            "Sistema fora do ar",
            "Operacao parada com urgencia",
            TicketCategory.TECHNICAL_SUPPORT,
            TicketUrgency.CRITICAL,
            TicketSentiment.FRUSTRATED,
        ),
        (
            "Segunda via de boleto",
            "Podem reenviar a fatura de novembro?",
            TicketCategory.BILLING,
            TicketUrgency.MEDIUM,
            TicketSentiment.NEUTRAL,
        ),
        (
            "Cobranca em duplicidade",
            "Se nao estornarem vou cancelar o contrato",
            TicketCategory.BILLING,
            TicketUrgency.HIGH,
            TicketSentiment.ANGRY,
        ),
        (
            "Erro no login SSO",
            "Usuarios bloqueados sem acesso",
            TicketCategory.ACCOUNT_ACCESS,
            TicketUrgency.HIGH,
            TicketSentiment.FRUSTRATED,
        ),
        (
            "Solicitacao de demo",
            "Queremos um orcamento para plano corporativo",
            TicketCategory.SALES_LEAD,
            TicketUrgency.MEDIUM,
            TicketSentiment.POSITIVE,
        ),
        (
            "Sugestao de melhoria",
            "Gostariamos de uma nova feature no roadmap",
            TicketCategory.FEATURE_REQUEST,
            TicketUrgency.LOW,
            TicketSentiment.POSITIVE,
        ),
        (
            "Duvida geral",
            "Qual o horario de atendimento?",
            TicketCategory.OTHER,
            TicketUrgency.LOW,
            TicketSentiment.NEUTRAL,
        ),
    ],
)
async def test_mock_provider_covers_all_keyword_branches(
    subject: str,
    message: str,
    expected_category: TicketCategory,
    expected_urgency: TicketUrgency,
    expected_sentiment: TicketSentiment,
) -> None:
    provider = MockLLMProvider()
    result = await provider.classify(build_request(subject=subject, message=message))

    assert result.llm_model == "mock"
    assert result.latency_ms >= 0
    assert result.classification.category is expected_category
    assert result.classification.urgency is expected_urgency
    assert result.classification.sentiment is expected_sentiment
