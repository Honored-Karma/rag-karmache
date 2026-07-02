from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import fitz
from tqdm import tqdm


@dataclass
class TextChunk:
    text: str
    source: str
    page: int
    chunk_index: int


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            split_at = text.rfind(" ", start, end)
            if split_at > start + chunk_size // 2:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def load_pdf(path: Path, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    doc = fitz.open(path)
    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = _clean_text(page.get_text("text"))
            if not text:
                continue
            for idx, piece in enumerate(_split_text(text, chunk_size, chunk_overlap)):
                chunks.append(
                    TextChunk(
                        text=piece,
                        source=path.name,
                        page=page_num + 1,
                        chunk_index=idx,
                    )
                )
    finally:
        doc.close()
    return chunks


def load_documents(
    docs_dir: Path, chunk_size: int, chunk_overlap: int
) -> list[TextChunk]:
    pdf_files = sorted(docs_dir.glob("**/*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"PDF не найдены в {docs_dir}")

    all_chunks: list[TextChunk] = []
    for pdf_path in tqdm(pdf_files, desc="Чтение PDF"):
        all_chunks.extend(load_pdf(pdf_path, chunk_size, chunk_overlap))
    return all_chunks
