"""Serves the chat page on top of the API.  Run: uvicorn ui:app --reload"""
from pathlib import Path

from fastapi.responses import FileResponse

from app import app


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "index.html")