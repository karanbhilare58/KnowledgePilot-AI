"""Uvicorn entrypoint. Importing this module requires complete auth/Qdrant config."""

from backend.api.runtime import create_app_from_environment

app = create_app_from_environment()