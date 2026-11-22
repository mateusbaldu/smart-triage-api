# SmartTriage API

[English](#english) | [Português](#português)

---

## English

An intelligent B2B ticket ingestion, classification, and routing microservice built with **FastAPI** and designed for **AWS Serverless (Lambda + API Gateway)**.

### Overview

SmartTriage API receives support tickets, leads, and incoming webhooks, protects against duplicates and traffic bursts using Redis, classifies messages with provider-agnostic Generative AI using Structured Outputs, persists transactional data and latency metrics in PostgreSQL, archives raw audit payloads to S3-compatible object storage, and dispatches real-time alerts for high-severity incidents.

### Tech Stack

- **Language & Framework:** Python 3.11+, FastAPI, Pydantic v2, Mangum (AWS Lambda ASGI)
- **Generative AI:** Google GenAI (`gemini-2.5-flash`), OpenAI-Compatible providers (OpenAI, Groq, DeepSeek, OpenRouter, Ollama/vLLM), Mock provider
- **Database & Migrations:** PostgreSQL 16, SQLAlchemy 2.0 (Async + `asyncpg`), Alembic
- **Cache, Rate Limiting & Idempotency:** Redis 7 (`redis.asyncio`)
- **Object Storage:** AWS S3 / MinIO (`boto3`)
- **Alerting:** Slack Block Kit, Discord, Telegram (`httpx`)
- **Tooling & Quality:** `uv`, Ruff, Pytest, `pytest-asyncio`, `pytest-cov`, Docker & Docker Compose, GitHub Actions

---

## Português

Um microsserviço inteligente de ingestão, classificação e roteamento de chamados B2B construído com **FastAPI** e preparado para arquitetura **Serverless na AWS (Lambda + API Gateway)**.

### Visão Geral

O SmartTriage API recebe chamados de suporte, leads e webhooks de entrada, protege contra duplicidades e picos de tráfego com Redis, classifica mensagens com IA Generativa agnóstica a provedor utilizando *Structured Outputs*, persiste dados transacionais e métricas de latência no PostgreSQL, arquiva payloads brutos para auditoria em Object Storage compatível com S3 e dispara alertas corporativos em tempo real para incidentes críticos.

### Stack Tecnológica

- **Linguagem e Framework:** Python 3.11+, FastAPI, Pydantic v2, Mangum (ASGI para AWS Lambda)
- **IA Generativa:** Google GenAI (`gemini-2.5-flash`), provedores compatíveis com OpenAI (OpenAI, Groq, DeepSeek, OpenRouter, Ollama/vLLM) e provedor Mock
- **Banco de Dados e Migrations:** PostgreSQL 16, SQLAlchemy 2.0 (Async + `asyncpg`), Alembic
- **Cache, Rate Limiting e Idempotência:** Redis 7 (`redis.asyncio`)
- **Object Storage:** AWS S3 / MinIO (`boto3`)
- **Alertas:** Slack Block Kit, Discord, Telegram (`httpx`)
- **Qualidade e Infra:** `uv`, Ruff, Pytest, `pytest-asyncio`, `pytest-cov`, Docker & Docker Compose, GitHub Actions
