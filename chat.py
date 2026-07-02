#!/usr/bin/env python3
"""Консольный чат с документами."""

import sys

from config import OLLAMA_MODEL
from rag_engine import RAGEngine
from vector_store import VectorStore


def main() -> int:
    store = VectorStore()
    if store.count() == 0:
        print("База пуста. Сначала проиндексируйте PDF:")
        print("  python ingest.py your_book.pdf")
        return 1

    print("=" * 60)
    print("  Локальный RAG-чат (kk / ru / en)")
    print(f"  Модель: {OLLAMA_MODEL} | Фрагментов в базе: {store.count()}")
    print("  Команды: /exit — выход, /sources — показать источники последнего ответа")
    print("=" * 60)

    engine = RAGEngine(store)
    last_sources: list[dict] = []

    while True:
        try:
            question = input("\nВы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nДо свидания!")
            break

        if not question:
            continue
        if question.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("До свидания!")
            break
        if question.lower() == "/sources":
            if not last_sources:
                print("Источники пока не запрашивались.")
                continue
            for i, hit in enumerate(last_sources, 1):
                print(f"  [{i}] {hit['source']}, стр. {hit['page']} — score {hit['score']:.2f}")
            continue

        print("\nАссистент: ", end="", flush=True)
        try:
            result = engine.ask(question)
        except Exception as exc:
            print(f"\nОшибка: {exc}")
            print("Убедитесь, что Ollama запущена: ollama serve")
            print(f"И модель скачана: ollama pull {OLLAMA_MODEL}")
            continue

        print(result["answer"])
        last_sources = result["sources"]

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
