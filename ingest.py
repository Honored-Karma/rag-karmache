#!/usr/bin/env python3
"""Индексация PDF-документов в локальную векторную базу."""

import argparse
import shutil
import sys
from pathlib import Path

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR
from pdf_loader import load_documents
from vector_store import VectorStore


def ingest_documents(
    pdf_paths: list[Path] | None = None,
    *,
    reset: bool = False,
    store: VectorStore | None = None,
) -> tuple[int, str]:
    """Индексирует PDF. Возвращает (код, сообщение)."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    if pdf_paths:
        for pdf in pdf_paths:
            src = Path(pdf)
            if not src.exists():
                return 1, f"Файл не найден: {src}"
            dest = DOCS_DIR / src.name
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)

    vector_store = store or VectorStore()
    if reset and vector_store.count() > 0:
        vector_store.reset()

    try:
        chunks = load_documents(DOCS_DIR, CHUNK_SIZE, CHUNK_OVERLAP)
    except FileNotFoundError as exc:
        return 1, str(exc)

    added = vector_store.add_chunks(chunks)
    msg = f"Готово: {vector_store.count()} фрагментов (добавлено/обновлено: {added})"
    return 0, msg


def main() -> int:
    parser = argparse.ArgumentParser(description="Индексация PDF для RAG")
    parser.add_argument(
        "pdfs",
        nargs="*",
        help="Пути к PDF (если не указаны — берутся все из папки documents/)",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Очистить индекс и переиндексировать заново",
    )
    args = parser.parse_args()

    paths = [Path(p) for p in args.pdfs] if args.pdfs else None
    code, msg = ingest_documents(paths, reset=args.reset)
    if code != 0:
        print(msg, file=sys.stderr)
        print(f"\nПоложите PDF в {DOCS_DIR} или передайте путь: python ingest.py book.pdf")
        return code

    print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
