"""FastAPI app entry. Run with: uvicorn api.app.main:app --reload"""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import settings
from .db import Base, engine, ensure_columns
from .predictor import get_predictor
from .routes import analytics as analytics_routes
from .routes import claims as claims_routes
from .routes import dashboard as dashboard_routes
from .routes import model as model_routes
from .routes import predict as predict_routes
from .seed import seed


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Eager-load model so the first request isn't slow.
    get_predictor()
    Base.metadata.create_all(engine)
    ensure_columns()
    if settings.seed_on_startup:
        seed(force=False)
    yield


app = FastAPI(
    title="Denial Prediction API",
    description="Predicts and explains insurance claim denial risk.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_routes.router)
app.include_router(claims_routes.router)
app.include_router(dashboard_routes.router)
app.include_router(analytics_routes.router)
app.include_router(model_routes.router)


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    return {"status": "ok"}
