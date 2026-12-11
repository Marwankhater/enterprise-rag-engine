from fastapi import APIRouter

from app.api.v1.endpoints import chat, feedback, ingest, sources

api_router = APIRouter()
api_router.include_router(chat.router)
api_router.include_router(ingest.router)
api_router.include_router(feedback.router)
api_router.include_router(sources.router)
