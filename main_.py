from fastapi import FastAPI
from pydantic import BaseModel
import os

from RAG import RAGPipeline, Agent


app = FastAPI(title="Air Quality RAG API")

# --- Config ---
URL_login = #

API_URL = #


token = #
# --- Init pipeline---
rag = RAGPipeline(API_URL, token)
agent = Agent(rag)

@app.on_event("startup")
def startup_event():
    print("Initializing..")
    rag.initialize()
    print("Ready!")


# --- Request model ---
class QuestionRequest(BaseModel):
    question: str


# --- Routes ---
@app.get("/")
def root():
    return {"message": "API is running"}


@app.post("/ask")
def ask_question(req: QuestionRequest):
    #answer = rag.ask(req.question)
    answer = agent.run(req.question)
    return {
        "question": req.question,
        "answer": answer
    }