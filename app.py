#!/usr/bin/env python3
"""Веб-интерфейс чата с документами (Gradio)."""

import shutil
from pathlib import Path
from typing import Generator

import gradio as gr

from config import DOCS_DIR, OLLAMA_MODEL
from ingest import ingest_documents
from rag_engine import RAGEngine, format_context
from vector_store import VectorStore

store = VectorStore()
engine = RAGEngine(store)


def get_status() -> str:
    return f"Фрагментов в базе: **{store.count()}** | LLM: `{OLLAMA_MODEL}`"


def upload_and_index(files) -> tuple[str, str]:
    if not files:
        return get_status(), "Загрузите хотя бы один PDF."

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in files:
        src = Path(f.name if hasattr(f, "name") else f)
        dest = DOCS_DIR / src.name
        shutil.copy2(src, dest)
        paths.append(dest)

    code, msg = ingest_documents(paths, store=store)
    if code != 0:
        return get_status(), f"Ошибка: {msg}"

    names = ", ".join(p.name for p in paths)
    return get_status(), f"Проиндексировано: {names}\n\n{msg}"


def chat_fn(
    message: str, history: list[dict]
) -> Generator[tuple[list[dict], str], None, None]:
    if not message.strip():
        yield history, ""
        return

    if store.count() == 0:
        yield history + [
            {"role": "user", "content": message},
            {
                "role": "assistant",
                "content": "База пуста. Загрузите PDF во вкладке «Документы».",
            },
        ], ""
        return

    hits = engine.retrieve(message)
    sources_md = "### Источники\n" + format_context(hits[:3])
    history = history + [{"role": "user", "content": message}]
    partial = ""

    try:
        for token in engine.ask_stream(message):
            partial += token
            yield history + [{"role": "assistant", "content": partial}], sources_md
    except Exception as exc:
        err = (
            f"Ошибка: {exc}\n\n"
            f"Запустите Ollama и скачайте модель:\n"
            f"`ollama pull {OLLAMA_MODEL}`"
        )
        yield history + [{"role": "assistant", "content": err}], sources_md


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="RAG Chat — kk / ru / en") as demo:
        gr.Markdown("# Локальный RAG по PDF\nКазахский · Русский · English")

        with gr.Tab("Чат"):
            status = gr.Markdown(get_status())
            chatbot = gr.Chatbot(height=480, type="messages")
            msg = gr.Textbox(
                label="Вопрос",
                placeholder="Спросите что угодно на казахском, русском или английском...",
            )
            sources = gr.Markdown()
            msg.submit(chat_fn, [msg, chatbot], [chatbot, sources]).then(
                lambda: "", None, msg
            )

        with gr.Tab("Документы"):
            gr.Markdown(
                f"Загрузите PDF (учебники, конспекты). Файлы сохраняются в `{DOCS_DIR}`."
            )
            upload = gr.File(file_count="multiple", file_types=[".pdf"], label="PDF")
            index_btn = gr.Button("Индексировать", variant="primary")
            index_log = gr.Markdown()
            index_btn.click(upload_and_index, upload, [status, index_log])

        demo.load(lambda: get_status(), None, status)

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="127.0.0.1", server_port=7860)
