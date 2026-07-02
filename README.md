# Rag-karmache!

**Локальный RAG-чат по PDF — без облака, на трёх языках.**

Закидываешь тяжёлый PDF (учебник, конспекты, базу знаний) — задаёшь вопросы на **казахском**, **русском** или **английском** — получаешь ответы с цитатами из документа. Всё работает на твоём компьютере: данные никуда не уходят.

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-black)](https://ollama.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)](https://gradio.app/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## Зачем этот проект

| Проблема | Решение |
|----------|---------|
| Учебник на 500+ страниц — искать глазами долго | Семантический поиск по смыслу, не по точному слову |
| ChatGPT не знает твои документы | RAG подставляет релевантные фрагменты в контекст |
| Не хочется светить данные в облако | Ollama + ChromaDB полностью локально |
| Вопросы на kk / ru / en | Мультиязычные эмбеддинги `BAAI/bge-m3` |

---

## Возможности

- **Индексация PDF** любого размера с прогресс-баром и сохранением на диск
- **Консольный чат** (`chat.py`) и **веб-интерфейс** (`app.py`) на Gradio
- **Мультиязычность** — вопрос и ответ на одном языке (kk · ru · en)
- **Источники** — каждый ответ ссылается на файл и номер страницы
- **Переиспользуемый индекс** — один раз проиндексировал, дальше только чат
- **Настраиваемость** — модель LLM, размер чанков, top-k через `.env`

---

## Как это работает

```mermaid
flowchart LR
    PDF[PDF документ] --> Loader[PyMuPDF]
    Loader --> Chunks[Чанки текста]
    Chunks --> Embed[BGE-M3 эмбеддинги]
    Embed --> Chroma[(ChromaDB)]

    Q[Вопрос пользователя] --> QEmbed[Эмбеддинг запроса]
    QEmbed --> Search[Поиск top-k]
    Chroma --> Search
    Search --> Ctx[Контекст + источники]
    Ctx --> Ollama[Ollama LLM]
    Ollama --> A[Ответ с цитатами]
```

1. PDF режется на перекрывающиеся фрагменты (~1000 символов)
2. Каждый фрагмент превращается в вектор и сохраняется в ChromaDB
3. При вопросе ищутся самые близкие по смыслу фрагменты
4. Ollama генерирует ответ строго на основе найденного контекста

---

## Быстрый старт

### Требования

- Python 3.11+ (рекомендуется 3.12)
- [Ollama](https://ollama.com/) — локальная LLM
- ~4 ГБ RAM минимум (8+ ГБ для `bge-m3`)

### 1. Клонировать и установить

```bash
git clone https://github.com/Honored-Karma/rag-karmache.git
cd rag-karmache

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Скачать LLM

```bash
ollama pull llama3.2
```

Для лучшего качества на русском и казахском:

```bash
ollama pull qwen2.5:7b
```

Затем в `.env`: `OLLAMA_MODEL=qwen2.5:7b`

### 3. Настроить (опционально)

```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS / Linux
```

### 4. Проиндексировать PDF

```bash
python ingest.py "C:\path\to\учебник.pdf"
```

Или положить файлы в `documents/` и запустить:

```bash
python ingest.py
python ingest.py --reset   # переиндексировать с нуля
```

> Первая индексация скачает модель эмбеддингов (~2 ГБ для `bge-m3`).

### 5. Общаться с документами

**Консоль:**

```bash
python chat.py
```

**Веб-интерфейс:**

```bash
python app.py
```

Откройте http://127.0.0.1:7860 — PDF можно загружать прямо в браузере.

---

## Примеры вопросов

```
Осы тараудың негізгі тұжырымдамалары қандай?
```
→ ответ на казахском

```
Объясни второй закон Ньютона простыми словами
```
→ ответ на русском

```
What are the main conclusions of chapter 5?
```
→ ответ на английском

---

## Стек технологий

| Слой | Технология | Зачем |
|------|------------|-------|
| PDF | [PyMuPDF](https://pymupdf.readthedocs.io/) | Быстрый парсинг тяжёлых PDF |
| Эмбеддинги | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | Мультиязычный поиск (kk/ru/en) |
| Векторная БД | [ChromaDB](https://www.trychroma.com/) | Локальное хранение индекса |
| LLM | [Ollama](https://ollama.com/) | Локальная генерация ответов |
| UI | [Gradio](https://gradio.app/) | Веб-чат из коробки |
| Язык | Python 3.11+ | |

---

## Структура проекта

```
rag-karmache/
├── documents/        # PDF для индексации
├── chroma_db/        # векторный индекс (создаётся автоматически)
├── ingest.py         # индексация PDF
├── chat.py           # консольный чат
├── app.py            # веб-чат (Gradio)
├── config.py         # настройки из .env
├── pdf_loader.py     # разбор и чанкинг PDF
├── vector_store.py   # ChromaDB + эмбеддинги
├── rag_engine.py     # поиск + генерация через Ollama
├── requirements.txt
└── .env.example
```

---

## Конфигурация

| Переменная | По умолчанию | Описание |
|------------|--------------|----------|
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Модель эмбеддингов |
| `OLLAMA_MODEL` | `llama3.2` | Локальная LLM |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Адрес Ollama |
| `CHUNK_SIZE` | `1000` | Размер фрагмента (символы) |
| `CHUNK_OVERLAP` | `200` | Перекрытие фрагментов |
| `TOP_K` | `6` | Фрагментов в контексте |

### Лёгкий режим (мало RAM)

```env
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
OLLAMA_MODEL=llama3.2
```

---

## Ограничения

- Сканированные PDF без текстового слоя не поддерживаются (нужен OCR)
- Качество ответов зависит от выбранной модели Ollama
- Первая загрузка моделей занимает время и место на диске

---

## Устранение проблем

| Симптом | Решение |
|---------|---------|
| `ollama` не найден | Установите [Ollama](https://ollama.com/) и перезапустите терминал |
| Ошибка `pip install` | Используйте Python 3.12 вместо 3.14 |
| Медленная индексация | Нормально для больших PDF; индекс кэшируется |
| Слабые ответы на казахском | `ollama pull qwen2.5:7b` или `llama3.1:8b` |
| База пуста | Сначала `python ingest.py your_file.pdf` |

---

## Автор

**[Honored-Karma](https://github.com/Honored-Karma)**

---

## Лицензия

MIT — используй свободно.
