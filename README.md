# SmartTriage API

[English](#english) | [Português](#português)

---

## English

An intelligent B2B ticket ingestion, classification, and routing microservice built with **FastAPI** and designed for **AWS Serverless (Lambda + API Gateway)**.

### Overview

SmartTriage API receives B2B support tickets, leads, and incoming webhooks, protects against duplicates and traffic bursts using **Redis**, classifies messages with **provider-agnostic Generative AI** using **Structured Outputs** (Pydantic v2), persists transactional data and latency metrics in **PostgreSQL**, archives raw audit payloads in **S3-compatible object storage** (AWS S3 / MinIO), and dispatches real-time alerts for `HIGH` and `CRITICAL` incidents across **Slack (Block Kit)**, **Discord**, or **Telegram**.

### Architecture

```mermaid
flowchart TD
    Client["B2B Client / Webhook"] -->|"POST /api/v1/triage"| APIGW["AWS API Gateway (HTTP API)"]
    APIGW --> Lambda["AWS Lambda (FastAPI + Mangum)"]

    subgraph Protection["Protection & Idempotency"]
        Lambda -->|"1. X-API-Key & Rate Limit (30 req/min)"| Redis[("Redis 7")]
        Lambda -->|"2. Atomic Lock (SET NX EX 60)"| Redis
    end

    subgraph AI["Provider-Agnostic LLM Layer"]
        Lambda -->|"3. BaseLLMProvider + Pydantic Schema"| Factory{"LLM Factory (LLM_PROVIDER)"}
        Factory -->|"gemini"| Gemini["Google Gemini (gemini-2.5-flash)"]
        Factory -->|"openai_compatible"| OpenAI["OpenAI / Groq / DeepSeek / OpenRouter / Ollama"]
        Factory -->|"anthropic"| Anthropic["Anthropic Claude"]
        Factory -->|"mock"| Mock["Mock Provider (Offline / CI)"]
    end

    subgraph Persistence["Persistence & Parallel Side Effects"]
        Lambda -->|"4. Persist Ticket + Classification + Latency"| Postgres[("PostgreSQL 16")]
        Lambda -->|"5. asyncio.gather before HTTP 201"| SideEffects["Post-Classification Tasks"]
        SideEffects -->|"5a. Audit JSON (boto3)"| S3[("AWS S3 / MinIO")]
        SideEffects -->|"5b. Rich Alert (if HIGH or CRITICAL)"| Alerts["Slack / Discord / Telegram"]
    end

    Lambda -->|"6. Update delivery status & cache 24h in Redis"| Response["HTTP 201 Created"]
```

### Key Engineering Decisions

- **`asyncio.gather()` before HTTP `201` (instead of `BackgroundTasks`):** AWS Lambda freezes the execution environment immediately after returning the response. Running S3 audit uploads and alert webhooks in parallel before responding guarantees execution and lets the service persist accurate `s3_audit_key` and `webhook_delivered` flags. Failures after retries degrade gracefully without aborting ticket creation.
- **Atomic Redis Idempotency & Security:** Locks are acquired atomically via `SET idemp:{key} "PROCESSING" NX EX 60` (`409 Conflict` for concurrent duplicates; `200 OK` + `X-Idempotency-Hit: true` from a 24h cache once completed). Business routes enforce constant-time `X-API-Key` validation (`secrets.compare_digest`) and a Redis-backed rate limit (`30 req/min`, returning `429 Too Many Requests` with `Retry-After`).
- **Provider-Agnostic LLM & Fallback Modes:** `app/services/llm_service.py` applies Strategy + Factory (`BaseLLMProvider`, `get_llm_provider()`) supporting `gemini`, `openai_compatible`, `anthropic`, and `mock`. Every response is validated against `LLMClassification`, recording `llm_model` and `llm_latency_ms`. On LLM failure, the Redis lock is released and `LLM_FALLBACK_MODE` controls recovery:
  - `error` (default): returns `503 Service Unavailable` with `Retry-After: 15`.
  - `manual_triage`: persists `status="PENDING_MANUAL_TRIAGE"` with deterministic fallback values (`urgency="HIGH"`, `category="OTHER"`, `sentiment="NEUTRAL"`, `confidence_score=0.0`, `suggested_team="Manual Triage"`), runs S3 + alert side effects, caches for 24h, and returns `201 Created`.
- **S3 / MinIO Parity & Fail-Fast Config:** Always uses `boto3` via `asyncio.to_thread` with no environment branching inside the storage service. Audit keys follow `{hash4}/audit/YYYY/MM/DD/{ticket_id}.json` (4-char SHA-256 hex prefix to avoid hot partitioning). `app/config.py` enforces fail-fast validation blocking empty buckets, partial AWS credentials, and local/non-HTTPS endpoints or `minioadmin` credentials when `ENVIRONMENT=production`.
- **Single-Snapshot Analytical SQL:** `GET /api/v1/tickets` uses `COUNT(id) OVER()` for consistent paginated totals in a single query (with fallback count only for empty pages when `offset > 0`). `GET /api/v1/metrics` computes totals, average latency, alert delivery rate, and breakdowns in a single PostgreSQL `GROUP BY GROUPING SETS` query.
- **Serverless Connection Lifecycle:** Uses SQLAlchemy `NullPool` (enabled via `DB_USE_NULL_POOL=true` or automatically in `test`/`production`) and per-request `redis.asyncio` dependency injection to avoid closed event-loop errors across Lambda warm starts.

### Tech Stack

- **Language & Framework:** Python 3.11+, FastAPI, Pydantic v2, Pydantic Settings, Mangum (AWS Lambda ASGI)
- **Generative AI:** Google GenAI (`gemini-2.5-flash`), OpenAI-Compatible providers (OpenAI, Groq, DeepSeek, OpenRouter, Ollama/vLLM), Anthropic, Mock provider
- **Database & Migrations:** PostgreSQL 16, SQLAlchemy 2.0 (Async + `asyncpg`), Alembic
- **Cache, Rate Limiting & Idempotency:** Redis 7 (`redis.asyncio`)
- **Object Storage:** AWS S3 / MinIO (`boto3`)
- **Alerting:** Slack Block Kit (official), Discord Embeds, Telegram Bot API (`httpx`)
- **Tooling & Quality:** `uv`, `taskipy`, Ruff, `mypy`, Pytest, `pytest-asyncio`, `pytest-cov`, Hypothesis, Docker & Docker Compose, GitHub Actions

### API Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/triage` | `X-API-Key` + `Idempotency-Key` | Ingest, classify, persist, archive to S3, and alert on `HIGH`/`CRITICAL` tickets |
| `GET` | `/api/v1/tickets` | `X-API-Key` | List tickets with filters (`urgency`, `category`, `status`) and pagination (`limit`, `offset`) |
| `GET` | `/api/v1/metrics` | `X-API-Key` | Aggregated ticket counts, average LLM latency, and alert delivery rate |
| `GET` | `/health` | Public | Verifies real PostgreSQL (`SELECT 1`) and Redis (`PING`) connectivity |

#### `POST /api/v1/triage`

Required headers: `X-API-Key`, `Idempotency-Key`.

Status codes: `201 Created` (new ticket), `200 OK` (idempotency cache hit with `X-Idempotency-Hit: true`), `400` (blank/invalid `Idempotency-Key`), `401` (missing/invalid API key), `409 Conflict` (concurrent request in progress), `429 Too Many Requests` (rate limit exceeded), `503 Service Unavailable` (LLM failure in `error` fallback mode, with `Retry-After: 15`).

```json
{
  "source": "support_form",
  "sender": "carlos.silva@client-company.com",
  "subject": "Billing system outage after update",
  "message": "Since 09:00 we cannot issue invoices. Urgent help needed!",
  "metadata": {
    "company_id": "comp_98765",
    "plan": "enterprise"
  }
}
```

#### `GET /api/v1/tickets`

Query parameters: `urgency` (`LOW` | `MEDIUM` | `HIGH` | `CRITICAL`), `category` (`BILLING` | `TECHNICAL_SUPPORT` | `SALES_LEAD` | `FEATURE_REQUEST` | `ACCOUNT_ACCESS` | `OTHER`), `status` (`CLASSIFIED` | `PENDING_MANUAL_TRIAGE`), `limit` (`1..100`, default `20`), `offset` (`0..100000`, default `0`).

*(Added in PR #18 — `feat/tickets-and-metrics-endpoints`.)*

#### `GET /api/v1/metrics`

Returns `total_tickets`, `by_urgency`, `by_category`, `avg_llm_latency_ms`, and `webhook_delivery_rate` (calculated exclusively over alert-eligible `HIGH` and `CRITICAL` tickets).

```json
{
  "total_tickets": 142,
  "by_urgency": { "CRITICAL": 12, "HIGH": 35, "MEDIUM": 60, "LOW": 35 },
  "by_category": { "TECHNICAL_SUPPORT": 58, "BILLING": 34, "SALES_LEAD": 28, "FEATURE_REQUEST": 14, "ACCOUNT_ACCESS": 8 },
  "avg_llm_latency_ms": 795.4,
  "webhook_delivery_rate": 0.98
}
```

*(Added in PR #18 — `feat/tickets-and-metrics-endpoints`.)*

#### `GET /health`

Returns `200 OK` when PostgreSQL and Redis are reachable, or `503 Service Unavailable` with `"status": "degraded"` otherwise.

### Quickstart (Local)

#### Option 1 — Full Stack with Docker Compose

```bash
cp .env.example .env
docker compose up -d --build --wait
```

Services started:
- **API & Swagger UI:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **PostgreSQL 16:** `localhost:5433` (override host port with `POSTGRES_HOST_PORT`)
- **Redis 7:** `localhost:6379`
- **MinIO S3 API / Console:** http://localhost:9000 / http://localhost:9001 (`minioadmin` / `minioadmin`, bucket `smart-triage-audit` created automatically)

Smoke test:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret-api-key" \
  -H "Idempotency-Key: evt_demo_001" \
  -d '{
    "source": "support_form",
    "sender": "carlos.silva@client-company.com",
    "subject": "Billing system outage after update",
    "message": "Since 09:00 we cannot issue invoices. Urgent help needed!",
    "metadata": { "company_id": "comp_98765", "plan": "enterprise" }
  }'
```

#### Option 2 — Local Development with `uv`

Keep `postgres`, `redis`, and `minio` running via Docker Compose, then run the API locally:

```bash
uv sync --frozen --all-groups
uv run task migrate
uv run task run
```

### Environment Variables

| Variable | Default (`app/config.py`) | Purpose |
| :--- | :--- | :--- |
| `ENVIRONMENT` | `development` | `development`, `test`, `staging`, or `production` |
| `APP_NAME` | `SmartTriage API` | FastAPI application title |
| `APP_VERSION` | `0.1.0` | FastAPI application version |
| `API_KEY` | `dev-secret-api-key` | Secret validated via `X-API-Key` header |
| `RATE_LIMIT_PER_MINUTE` | `30` | Maximum requests per minute per API key |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5433/smart_triage` | Async PostgreSQL connection string |
| `DB_USE_NULL_POOL` | `false` | Force SQLAlchemy `NullPool` (auto-enabled in `test`/`production`) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `LLM_PROVIDER` | `gemini` (`.env.example`: `mock`) | `gemini`, `openai_compatible`, `anthropic`, or `mock` |
| `LLM_MODEL` | `gemini-2.5-flash` | Model identifier sent to the selected LLM provider |
| `LLM_API_KEY` | `""` | API key for Gemini / OpenAI-compatible / Anthropic |
| `LLM_BASE_URL` | `""` | Custom endpoint for OpenAI-compatible providers (e.g., Groq, Ollama) |
| `LLM_TIMEOUT_SECONDS` | `15.0` | Timeout per LLM request |
| `LLM_MAX_RETRIES` | `1` | Retry attempts on transient LLM errors (`0..5`) |
| `LLM_FALLBACK_MODE` | `error` | Behavior on LLM failure: `error` (`503`) or `manual_triage` (`201`) |
| `S3_BUCKET_NAME` | `smart-triage-audit` | Target bucket for audit JSON payloads |
| `S3_ENDPOINT_URL` | `""` (local: `http://localhost:9000`) | Leave empty in AWS production to use native S3 + IAM Role |
| `S3_REGION` | `us-east-1` | AWS/S3 region |
| `AWS_ACCESS_KEY_ID` | `""` (local: `minioadmin`) | Leave empty in AWS production (IAM Role only) |
| `AWS_SECRET_ACCESS_KEY` | `""` (local: `minioadmin`) | Leave empty in AWS production (IAM Role only) |
| `ALERT_PROVIDER` | `slack` | `slack`, `discord`, or `telegram` |
| `ALERT_WEBHOOK_URL` | `""` | Incoming webhook URL for Slack or Discord |
| `TELEGRAM_BOT_TOKEN` | `""` | Bot token when `ALERT_PROVIDER=telegram` |
| `TELEGRAM_CHAT_ID` | `""` | Target chat ID when `ALERT_PROVIDER=telegram` |

### Testing & Quality Pipeline

```bash
uv run task verify
uv run task verify:full
uv run task test-unit
uv run task typecheck
uv run task lint
uv run task format
```

- `uv run task verify` runs `mypy app scripts`, `ruff check .`, `ruff format --check .`, and selective unit tests based on `git diff` (`scripts/test_tia.py`).
- `uv run task verify:full` runs type checking, linting, formatting checks, and the full unit + integration suite (requires Docker Compose services running) enforcing **>= 90% coverage**.
- GitHub Actions (`.github/workflows/ci.yml`) runs Ruff lint/format, starts the full Docker Compose stack, runs `uv run pytest` with coverage enforcement, and executes a real smoke test against `http://localhost:8000/health`.

### Project Structure

```text
smart-triage-api/
├── .github/workflows/ci.yml      # CI pipeline (Ruff, Docker Compose, Pytest, smoke test)
├── alembic/                      # Async Alembic migrations
├── app/
│   ├── api/v1/                   # FastAPI routers (health, triage; tickets & metrics in PR #18)
│   ├── models/ticket.py          # SQLAlchemy 2.0 ORM model
│   ├── schemas/ticket.py         # Pydantic v2 request/response & LLM schemas
│   ├── services/                 # llm_service, redis_service, s3_service, webhook_service
│   ├── config.py                 # pydantic-settings + fail-fast S3 validation
│   ├── database.py               # Async engine (NullPool support) & session factory
│   ├── dependencies.py           # X-API-Key, rate limit, idempotency header & factories
│   └── main.py                   # FastAPI app & Mangum AWS Lambda handler
├── scripts/test_tia.py           # Git-diff Test Impact Analysis runner
├── tests/
│   ├── unit/                     # Isolated unit & Hypothesis property-based tests
│   └── integration/              # End-to-end tests against real Postgres, Redis & MinIO
├── docker-compose.yml            # Local API, Postgres, Redis, MinIO & bucket init
├── Dockerfile                    # Application container image
├── pyproject.toml                # Dependencies, Ruff, mypy, Pytest, Coverage & taskipy
└── .env.example                  # Environment variable template
```

### Roadmap

- **Stage 1 — Completed:** Bootstrap, Docker Compose stack, `GET /health`, and CI gatekeeper.
- **Stage 2 — Completed:** PostgreSQL model, Alembic migrations, Pydantic schemas, and provider-agnostic LLM service.
- **Stage 3 — Completed:** Redis atomic idempotency/rate limiting, `X-API-Key` auth, S3/MinIO audit service, and multi-channel alert webhooks.
- **Stage 4 — Completed:** `POST /api/v1/triage` (merged), `GET /api/v1/tickets` and `GET /api/v1/metrics` (PR #18).
- **Stage 5 — Next:** AWS Lambda CD pipeline (`.github/workflows/deploy-lambda.yml`), cloud provisioning (Neon, Upstash, S3, IAM, API Gateway), and portfolio evidence/screenshots.

---

## Português

Um microsserviço inteligente de ingestão, classificação e roteamento de chamados B2B construído com **FastAPI** e preparado para arquitetura **Serverless na AWS (Lambda + API Gateway)**.

### Visão Geral

O SmartTriage API recebe chamados de suporte B2B, leads e webhooks de entrada, protege contra duplicidades e picos de tráfego com **Redis**, classifica mensagens com **IA Generativa agnóstica a provedor** utilizando **Structured Outputs** (Pydantic v2), persiste dados transacionais e métricas de latência no **PostgreSQL**, arquiva payloads brutos para auditoria em **Object Storage compatível com S3** (AWS S3 / MinIO) e dispara alertas em tempo real para incidentes `HIGH` e `CRITICAL` via **Slack (Block Kit)**, **Discord** ou **Telegram**.

### Arquitetura

```mermaid
flowchart TD
    Client["Cliente B2B / Webhook"] -->|"POST /api/v1/triage"| APIGW["AWS API Gateway (HTTP API)"]
    APIGW --> Lambda["AWS Lambda (FastAPI + Mangum)"]

    subgraph Protection["Proteção e Idempotência"]
        Lambda -->|"1. X-API-Key e Rate Limit (30 req/min)"| Redis[("Redis 7")]
        Lambda -->|"2. Lock Atômico (SET NX EX 60)"| Redis
    end

    subgraph AI["Camada LLM Agnóstica"]
        Lambda -->|"3. BaseLLMProvider + Schema Pydantic"| Factory{"LLM Factory (LLM_PROVIDER)"}
        Factory -->|"gemini"| Gemini["Google Gemini (gemini-2.5-flash)"]
        Factory -->|"openai_compatible"| OpenAI["OpenAI / Groq / DeepSeek / OpenRouter / Ollama"]
        Factory -->|"anthropic"| Anthropic["Anthropic Claude"]
        Factory -->|"mock"| Mock["Mock Provider (Offline / CI)"]
    end

    subgraph Persistence["Persistência e Efeitos Colaterais"]
        Lambda -->|"4. Salva Ticket + Classificação + Latência"| Postgres[("PostgreSQL 16")]
        Lambda -->|"5. asyncio.gather antes do HTTP 201"| SideEffects["Tarefas Pós-Classificação"]
        SideEffects -->|"5a. Auditoria JSON (boto3)"| S3[("AWS S3 / MinIO")]
        SideEffects -->|"5b. Alerta Rich Card (se HIGH ou CRITICAL)"| Alerts["Slack / Discord / Telegram"]
    end

    Lambda -->|"6. Atualiza entrega e cacheia 24h no Redis"| Response["HTTP 201 Created"]
```

### Principais Decisões de Engenharia

- **`asyncio.gather()` antes do HTTP `201` (em vez de `BackgroundTasks`):** no AWS Lambda a CPU é congelada assim que a resposta HTTP é enviada. Executar upload no S3 e disparo de webhook em paralelo antes da resposta garante execução confiável e registro exato de `s3_audit_key` e `webhook_delivered`. Falhas após os retries degradam graciosamente sem abortar o `201 Created`.
- **Idempotência Atômica e Segurança no Redis:** lock atômico `SET idemp:{key} "PROCESSING" NX EX 60` (`409 Conflict` para chamadas concorrentes; `200 OK` + `X-Idempotency-Hit: true` do cache de 24h após conclusão). As rotas de negócio validam `X-API-Key` em tempo constante (`secrets.compare_digest`) e aplicam rate limit no Redis (`30 req/min`, retornando `429 Too Many Requests` com `Retry-After`).
- **LLM Agnóstica e Modos de Fallback:** `app/services/llm_service.py` usa Strategy + Factory (`BaseLLMProvider`, `get_llm_provider()`) suportando `gemini`, `openai_compatible`, `anthropic` e `mock`. Toda saída é validada com `LLMClassification`, registrando `llm_model` e `llm_latency_ms`. Em falha da LLM, o lock do Redis é liberado e `LLM_FALLBACK_MODE` define o comportamento:
  - `error` (padrão): retorna `503 Service Unavailable` com `Retry-After: 15`.
  - `manual_triage`: persiste `status="PENDING_MANUAL_TRIAGE"` com contingência tipada (`urgency="HIGH"`, `category="OTHER"`, `sentiment="NEUTRAL"`, `confidence_score=0.0`, `suggested_team="Manual Triage"`), executa S3 + alerta Slack, cacheia por 24h e retorna `201 Created`.
- **Paridade S3 / MinIO e Validação *Fail-Fast*:** sempre usa `boto3` via `asyncio.to_thread` sem `if environment == "production"` no serviço S3. As chaves seguem `{hash4}/audit/YYYY/MM/DD/{ticket_id}.json` (prefixo SHA-256 hex de 4 chars para evitar *hot partitioning*). `app/config.py` bloqueia bucket vazio, credenciais parciais e, em produção, endpoints locais/não-HTTPS ou credenciais `minioadmin`.
- **SQL Analítico em Snapshot Único:** `GET /api/v1/tickets` usa `COUNT(id) OVER()` para retornar itens e total na mesma query (com fallback de contagem apenas em página vazia com `offset > 0`). `GET /api/v1/metrics` agrega totais, latência média, taxa de entrega de alertas e quebras por urgência/categoria em uma única query PostgreSQL com `GROUP BY GROUPING SETS`.
- **Ciclo de Vida Serverless:** usa `NullPool` no SQLAlchemy (via `DB_USE_NULL_POOL=true` ou automaticamente em `test`/`production`) e injeção por requisição para `redis.asyncio`, evitando erros de event loop fechado em *warm starts* da Lambda.

### Stack Tecnológica

- **Linguagem e Framework:** Python 3.11+, FastAPI, Pydantic v2, Pydantic Settings, Mangum (ASGI para AWS Lambda)
- **IA Generativa:** Google GenAI (`gemini-2.5-flash`), provedores compatíveis com OpenAI (OpenAI, Groq, DeepSeek, OpenRouter, Ollama/vLLM), Anthropic e provedor Mock
- **Banco de Dados e Migrations:** PostgreSQL 16, SQLAlchemy 2.0 (Async + `asyncpg`), Alembic
- **Cache, Rate Limiting e Idempotência:** Redis 7 (`redis.asyncio`)
- **Object Storage:** AWS S3 / MinIO (`boto3`)
- **Alertas:** Slack Block Kit (oficial), Discord Embeds, Telegram Bot API (`httpx`)
- **Ferramentas e Qualidade:** `uv`, `taskipy`, Ruff, `mypy`, Pytest, `pytest-asyncio`, `pytest-cov`, Hypothesis, Docker & Docker Compose, GitHub Actions

### Endpoints da API

| Método | Endpoint | Autenticação | Descrição |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/triage` | `X-API-Key` + `Idempotency-Key` | Ingere, classifica, persiste, audita no S3 e alerta chamados `HIGH`/`CRITICAL` |
| `GET` | `/api/v1/tickets` | `X-API-Key` | Lista chamados com filtros (`urgency`, `category`, `status`) e paginação (`limit`, `offset`) |
| `GET` | `/api/v1/metrics` | `X-API-Key` | Indicadores agregados, latência média da LLM e taxa de entrega de alertas |
| `GET` | `/health` | Pública | Verifica conectividade real com PostgreSQL (`SELECT 1`) e Redis (`PING`) |

#### `POST /api/v1/triage`

Headers obrigatórios: `X-API-Key`, `Idempotency-Key`.

Status codes: `201 Created` (novo ticket), `200 OK` (cache de idempotência com `X-Idempotency-Hit: true`), `400` (`Idempotency-Key` inválida/vazia), `401` (`X-API-Key` ausente/inválida), `409 Conflict` (requisição concorrente em andamento), `429 Too Many Requests` (rate limit excedido), `503 Service Unavailable` (falha na LLM em modo `error`, com `Retry-After: 15`).

#### `GET /api/v1/tickets`

Parâmetros de consulta: `urgency` (`LOW` | `MEDIUM` | `HIGH` | `CRITICAL`), `category` (`BILLING` | `TECHNICAL_SUPPORT` | `SALES_LEAD` | `FEATURE_REQUEST` | `ACCOUNT_ACCESS` | `OTHER`), `status` (`CLASSIFIED` | `PENDING_MANUAL_TRIAGE`), `limit` (`1..100`, padrão `20`), `offset` (`0..100000`, padrão `0`).

*(Adicionado no PR #18 — `feat/tickets-and-metrics-endpoints`.)*

#### `GET /api/v1/metrics`

Retorna `total_tickets`, `by_urgency`, `by_category`, `avg_llm_latency_ms` e `webhook_delivery_rate` (calculado exclusivamente sobre chamados elegíveis para alerta: `HIGH` e `CRITICAL`).

*(Adicionado no PR #18 — `feat/tickets-and-metrics-endpoints`.)*

#### `GET /health`

Retorna `200 OK` quando PostgreSQL e Redis estão acessíveis, ou `503 Service Unavailable` com `"status": "degraded"` caso alguma dependência falhe.

### Início Rápido (Local)

#### Opção 1 — Stack Completa via Docker Compose

```bash
cp .env.example .env
docker compose up -d --build --wait
```

Serviços disponíveis:
- **API e Swagger UI:** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health
- **PostgreSQL 16:** `localhost:5433` (porta configurável via `POSTGRES_HOST_PORT`)
- **Redis 7:** `localhost:6379`
- **MinIO S3 API / Console:** http://localhost:9000 / http://localhost:9001 (`minioadmin` / `minioadmin`, bucket `smart-triage-audit` criado automaticamente)

Teste rápido:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-secret-api-key" \
  -H "Idempotency-Key: evt_demo_001" \
  -d '{
    "source": "support_form",
    "sender": "carlos.silva@empresa-cliente.com.br",
    "subject": "Sistema de faturamento fora do ar",
    "message": "Desde as 09h nao conseguimos emitir notas fiscais. Precisamos de ajuda urgente!",
    "metadata": { "company_id": "comp_98765", "plan": "enterprise" }
  }'
```

#### Opção 2 — Desenvolvimento Local com `uv`

Mantenha `postgres`, `redis` e `minio` ativos via Docker Compose e execute a API localmente:

```bash
uv sync --frozen --all-groups
uv run task migrate
uv run task run
```

### Variáveis de Ambiente

| Variável | Padrão (`app/config.py`) | Finalidade |
| :--- | :--- | :--- |
| `ENVIRONMENT` | `development` | `development`, `test`, `staging` ou `production` |
| `APP_NAME` | `SmartTriage API` | Título da aplicação FastAPI |
| `APP_VERSION` | `0.1.0` | Versão da aplicação FastAPI |
| `API_KEY` | `dev-secret-api-key` | Segredo validado via header `X-API-Key` |
| `RATE_LIMIT_PER_MINUTE` | `30` | Limite de requisições por minuto por chave |
| `DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5433/smart_triage` | String de conexão assíncrona do PostgreSQL |
| `DB_USE_NULL_POOL` | `false` | Força `NullPool` no SQLAlchemy (ativo automaticamente em `test`/`production`) |
| `REDIS_URL` | `redis://localhost:6379/0` | URL de conexão do Redis |
| `LLM_PROVIDER` | `gemini` (`.env.example`: `mock`) | `gemini`, `openai_compatible`, `anthropic` ou `mock` |
| `LLM_MODEL` | `gemini-2.5-flash` | Identificador do modelo enviado ao provedor LLM |
| `LLM_API_KEY` | `""` | Chave da API para Gemini / OpenAI-compatible / Anthropic |
| `LLM_BASE_URL` | `""` | URL customizada para provedores compatíveis com OpenAI (ex.: Groq, Ollama) |
| `LLM_TIMEOUT_SECONDS` | `15.0` | Timeout por requisição para a LLM |
| `LLM_MAX_RETRIES` | `1` | Tentativas de retry em falhas transitórias da LLM (`0..5`) |
| `LLM_FALLBACK_MODE` | `error` | Comportamento em falha da LLM: `error` (`503`) ou `manual_triage` (`201`) |
| `S3_BUCKET_NAME` | `smart-triage-audit` | Bucket destino dos payloads JSON de auditoria |
| `S3_ENDPOINT_URL` | `""` (local: `http://localhost:9000`) | Deixar vazio em produção na AWS para usar S3 nativo + IAM Role |
| `S3_REGION` | `us-east-1` | Região AWS/S3 |
| `AWS_ACCESS_KEY_ID` | `""` (local: `minioadmin`) | Deixar vazio em produção na AWS (apenas IAM Role) |
| `AWS_SECRET_ACCESS_KEY` | `""` (local: `minioadmin`) | Deixar vazio em produção na AWS (apenas IAM Role) |
| `ALERT_PROVIDER` | `slack` | `slack`, `discord` ou `telegram` |
| `ALERT_WEBHOOK_URL` | `""` | URL de webhook para Slack ou Discord |
| `TELEGRAM_BOT_TOKEN` | `""` | Token do bot quando `ALERT_PROVIDER=telegram` |
| `TELEGRAM_CHAT_ID` | `""` | Chat ID destino quando `ALERT_PROVIDER=telegram` |

### Testes e Pipeline de Qualidade

```bash
uv run task verify
uv run task verify:full
uv run task test-unit
uv run task typecheck
uv run task lint
uv run task format
```

- `uv run task verify` executa `mypy app scripts`, `ruff check .`, `ruff format --check .` e testes unitários seletivos baseados em `git diff` (`scripts/test_tia.py`).
- `uv run task verify:full` executa typecheck, lint, formatação e toda a suíte unitária + integração (requer Docker Compose ativo) com meta de **cobertura >= 90%**.
- O CI no GitHub Actions (`.github/workflows/ci.yml`) roda Ruff, sobe toda a stack Docker Compose, executa `uv run pytest` validando cobertura e faz smoke test em `http://localhost:8000/health`.

### Estrutura do Projeto

```text
smart-triage-api/
├── .github/workflows/ci.yml      # Pipeline de CI (Ruff, Docker Compose, Pytest, smoke test)
├── alembic/                      # Migrations assíncronas do Alembic
├── app/
│   ├── api/v1/                   # Rotas FastAPI (health, triage; tickets e metrics no PR #18)
│   ├── models/ticket.py          # Modelo ORM SQLAlchemy 2.0
│   ├── schemas/ticket.py         # Schemas Pydantic v2 e contrato Structured Output
│   ├── services/                 # llm_service, redis_service, s3_service, webhook_service
│   ├── config.py                 # pydantic-settings + validação fail-fast de S3
│   ├── database.py               # Engine assíncrona (suporte a NullPool) e sessão
│   ├── dependencies.py           # X-API-Key, rate limit, idempotência e factories
│   └── main.py                   # Instância FastAPI e handler Mangum (AWS Lambda)
├── scripts/test_tia.py           # Executor de Test Impact Analysis via git diff
├── tests/
│   ├── unit/                     # Testes unitários isolados e property-based (Hypothesis)
│   └── integration/              # Testes ponta a ponta com Postgres, Redis e MinIO reais
├── docker-compose.yml            # Stack local (API, Postgres, Redis, MinIO e init do bucket)
├── Dockerfile                    # Imagem da aplicação
├── pyproject.toml                # Dependências, Ruff, mypy, Pytest, cobertura e taskipy
└── .env.example                  # Template de variáveis de ambiente
```

### Roadmap

- **Etapa 1 — Concluída:** Bootstrap, stack Docker Compose, `GET /health` e CI gatekeeper.
- **Etapa 2 — Concluída:** Modelo PostgreSQL, migrations Alembic, schemas Pydantic e serviço LLM agnóstico.
- **Etapa 3 — Concluída:** Idempotência/rate limit atômicos no Redis, autenticação `X-API-Key`, auditoria S3/MinIO e alertas multi-canal.
- **Etapa 4 — Concluída:** `POST /api/v1/triage` (mergeado), `GET /api/v1/tickets` e `GET /api/v1/metrics` (PR #18).
- **Etapa 5 — Próxima:** Pipeline de CD para AWS Lambda (`.github/workflows/deploy-lambda.yml`), provisionamento cloud (Neon, Upstash, S3, IAM, API Gateway) e evidências visuais de portfólio.
