from __future__ import annotations

import os
from typing import Generator

import ollama
from langdetect import detect, LangDetectException

from config import OLLAMA_HOST, OLLAMA_MODEL, TOP_K
from vector_store import VectorStore

SYSTEM_PROMPT = """Ты — локальный ассистент по документам. Отвечай только на основе предоставленного контекста.
Если в контексте нет ответа — честно скажи, что в документах этого нет.
Отвечай на том же языке, на котором задан вопрос (казахский, русский или английский).
Будь точным, структурированным и ссылайся на источники в формате [файл, стр. N]."""


def detect_language(text: str) -> str:
    try:
        code = detect(text)
    except LangDetectException:
        return "ru"
    mapping = {"kk": "казахском", "ru": "русском", "en": "английском"}
    return mapping.get(code, "русском")


def format_context(hits: list[dict]) -> str:
    if not hits:
        return "Контекст не найден."
    parts = []
    for i, hit in enumerate(hits, 1):
        parts.append(
            f"[{i}] {hit['source']}, стр. {hit['page']} (релевантность: {hit['score']:.2f})\n"
            f"{hit['text']}"
        )
    return "\n\n".join(parts)


class RAGEngine:
    def __init__(self, store: VectorStore | None = None):
        self.store = store or VectorStore()
        os.environ.setdefault("OLLAMA_HOST", OLLAMA_HOST)

    def retrieve(self, question: str, top_k: int = TOP_K) -> list[dict]:
        return self.store.search(question, top_k=top_k)

    def build_prompt(self, question: str, hits: list[dict]) -> str:
        lang = detect_language(question)
        context = format_context(hits)
        return (
            f"Контекст из документов:\n\n{context}\n\n"
            f"Вопрос (на {lang} языке): {question}\n\n"
            "Ответ:"
        )

    def ask(self, question: str, top_k: int = TOP_K) -> dict:
        hits = self.retrieve(question, top_k=top_k)
        prompt = self.build_prompt(question, hits)

        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        answer = response["message"]["content"]
        return {"answer": answer, "sources": hits}

    def ask_stream(
        self, question: str, top_k: int = TOP_K
    ) -> Generator[str, None, dict]:
        hits = self.retrieve(question, top_k=top_k)
        prompt = self.build_prompt(question, hits)

        stream = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            stream=True,
        )

        full = []
        for chunk in stream:
            token = chunk["message"]["content"]
            if token:
                full.append(token)
                yield token

        return {"answer": "".join(full), "sources": hits}
