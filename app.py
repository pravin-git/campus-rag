import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer

app = FastAPI(title="PICT Placements API")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=300)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question):
    try:
        return {"answer": answer(body.question.strip())}
    except Exception:
        # Full details go to your terminal, not to the user
        logging.exception("Could not answer the question")
        raise HTTPException(status_code=502, detail="Could not get an answer. Try again.")