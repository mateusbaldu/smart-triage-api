from fastapi import FastAPI
from mangum import Mangum

from app.api.v1.health import router as health_router
from app.api.v1.metrics import router as metrics_router
from app.api.v1.tickets import router as tickets_router
from app.api.v1.triage import router as triage_router
from app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
    )
    application.include_router(health_router)
    application.include_router(triage_router)
    application.include_router(tickets_router)
    application.include_router(metrics_router)
    return application


app = create_app()
handler = Mangum(app)
