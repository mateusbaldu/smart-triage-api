import pytest

from app.config import Settings
from app.schemas.ticket import (
    LLMClassification,
    TicketCategory,
    TicketSentiment,
    TicketUrgency,
    TriageRequest,
)
from app.services.llm_service import get_llm_provider


def has_live_llm_configuration() -> bool:
    settings = Settings()
    if settings.llm_provider == "gemini":
        return bool(settings.llm_api_key.strip())
    if settings.llm_provider == "openai_compatible":
        return bool(settings.llm_api_key.strip() or settings.llm_base_url.strip())
    return False


@pytest.mark.asyncio
@pytest.mark.skipif(
    not has_live_llm_configuration(),
    reason="Requires LLM_PROVIDER=gemini or openai_compatible configured in environment.",
)
async def test_live_llm_provider_connection_and_structured_output() -> None:
    settings = Settings()
    provider = get_llm_provider(settings)
    request = TriageRequest(
        source="support_form",
        sender="carlos.silva@empresa-cliente.com.br",
        subject="Sistema de faturamento fora do ar apos atualizacao",
        message=(
            "Ola, desde as 09h nao conseguimos emitir notas fiscais na plataforma. "
            "Temos 40 caminhoes parados aguardando NF. Precisamos de ajuda urgente!"
        ),
        metadata={"company_id": "comp_98765", "plan": "enterprise"},
    )

    result = await provider.classify(request)

    assert result.llm_model == settings.llm_model
    assert result.latency_ms >= 0
    assert isinstance(result.classification, LLMClassification)
    assert result.classification.category in set(TicketCategory)
    assert result.classification.urgency in set(TicketUrgency)
    assert result.classification.sentiment in set(TicketSentiment)
    assert 0.0 <= result.classification.confidence_score <= 1.0
    assert len(result.classification.summary.strip()) > 0
    assert len(result.classification.suggested_team.strip()) > 0
