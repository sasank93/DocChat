# DocChat: a RAG chatbot for your documents

Upload PDFs, Word files, text, images, web pages or YouTube links, then ask questions.
Answers come from your sources only, with numbered citations, the supporting sentence
highlighted, and a "not found" reply when the sources don't contain the answer.
Works completely free: no API key and nothing else to install.

## Features

| Area | What it does |
|---|---|
| **Audio Overview** | **NotebookLM-style podcasts**: two AI hosts (Alex & Sam) discuss sources across 4 formats (Deep Dive, Brief, Critique, Debate) with text-to-speech audio playback |
| **Studio & Study** | Multi-format **summaries** (Executive Brief, Bullets, Outline, Timeline, FAQ, Glossary, Briefing), **flashcards**, **practice quizzes**, and **study plans** |
| **Notes & Pins** | Persistent **Pinboard** to save answers, record research notes, tag, and export to Markdown |
| **Sources** | PDF, DOCX, TXT, MD, **scanned PDFs and images (OCR)**, **web pages**, **YouTube transcripts**, plus **Source Viewer** |
| **Search** | **Hybrid search** (meaning + exact words), optional **cross-encoder re-ranker**, relevance cutoff |
| **Chunking** | `fixed` (overlapping windows) or `paragraph` (keeps paragraphs and headings together) |
| **Deep read** | The model reads the **whole document** and explains it, like pasting it into ChatGPT or Claude: summaries, "what is this about?", follow-ups. A brief is written automatically when you add a source |
| **Answers** | Free mode (best-matching sentences) or a language model: built-in local model, Ollama, or Claude. **Streamed** word by word |
| **Trust** | Citations `[1]`, **highlighted supporting sentence**, refuses when nothing relevant is found |
| **Workspace** | **Multiple collections** (e.g. "Notes", "Papers"), **chat export** to Markdown |
| **Quality** | `evaluate.py` compares setups on hit rate, MRR and refusal accuracy; **query log** shows weak matches |
| **Engineering** | pytest suite (65 tests), GitHub Actions CI, Dockerfile, deploy notes |

## How it works

```
INDEXING (once per source)                    ANSWERING (every question)
  file / URL / video                            question
   | load       rag/loader.py, web.py, ocr.py    | rewrite follow-ups into a standalone query
  pages (+ OCR for scans)                        | search: semantic + keyword (BM25), fused with RRF
   | chunk      rag/chunking.py                  | relevance gate (meaning OR shared words)
  chunks                                         | optional re-rank with a cross-encoder
   | embed      rag/vectorstore.py               | prompt: excerpts + question  -> model streams answer
  vectors + BM25 index, saved in index/<name>/   | or free mode: best-matching sentences
                                                 | show answer + sources with highlighted sentence
```

**Hybrid search.** Embeddings find similar *meaning* but can miss exact names, acronyms and
codes. BM25 finds exact words but misses paraphrases. Each produces a ranking and
Reciprocal Rank Fusion merges them: `score = sum of 1 / (60 + rank)` over both lists.

**Relevance gate.** A chunk counts as relevant if its cosine similarity to the question is at least
the "Minimum relevance" setting (0.25), or it contains at least 60% of the question's words. If nothing
passes, the language model is never called, which cuts hallucination and cost.

**Re-ranker.** Search compares question and chunk separately. A cross-encoder reads them together,
which is slower but more accurate, so it re-scores the top ~12 candidates and keeps the best `k`.

**Evaluation.** `evaluate.py` measures retrieval on your own questions, including questions that
have *no* answer in the documents (the bot should refuse those).

## Deep read: ChatGPT / Claude-style answers

Search finds a few matching passages, so it is good at *finding a fact* but cannot *explain a document*.
With a language model switched on, DocChat can instead let the model **read the whole text**:

| Situation | What happens |
|---|---|
| You add a file or link | A **brief** appears: what it is, key points, important details, and questions worth asking |
| Documents fit the model's budget | The full text goes to the model with page markers, so answers cite `[file, p.3]` |
| Very long documents + Claude | Each section is condensed into notes once (cached in `index/<collection>/pages.json`), then answers use the notes |
| Very long documents + a small local model | Falls back to normal search, and the sidebar says so |
| No model at all | Specific questions are quoted as before. Broad questions ("what is this about?") get an honest preview of how the document opens (contents pages skipped), not random sentences |

Budgets (characters read per question): Claude ~350,000, Ollama ~24,000, built-in local model ~8,000.
Claude prompt-caches the document, so follow-up questions are cheaper and faster. The prompt tells the model to
treat document text as data and ignore any instructions written inside it.

Turn it on with `ANTHROPIC_API_KEY` in `.env` (best), or run Ollama (free). Sources added before this feature
existed need to be removed and added again once, so their full text can be stored.

## Setup

## Quickstart: Ice & Blue Pure Python GUI (Recommended)

Run the fast, modern **Ice & Blue** NotebookLM interface with pure Python (no Streamlit needed):

```powershell
.\.venv\Scripts\Activate.ps1
python gui.py
```
This opens **http://127.0.0.1:5000** automatically with:
- ❄️ **Ice & Blue Glassmorphic UI**: Ultra-clean frosted glass workspace with Lucide icons.
- 💬 **ChatGPT-Style Streaming Conversation**: Fast, direct answers with zero thought-process clutter.
- 📚 **Grounded Citations `[1]`, `[2]`**: Instant passage references with page and unit metadata.
- 📺 **Curated YouTube Recommendations**: Smart keyword tutorial search links for every concept.
- 💡 **Dynamic Suggested Questions**: Context-aware exploration prompts above the input bar.
- 🎙️ **Audio Overview & Podcasts**: Two-host podcasts (Alex & Sam) across 4 formats with MP3 download.
- 🚀 **Built-in AI SaaS Landing Page**: Conversion-focused landing page available at `/landing`.

---

## Alternative: Streamlit App

```powershell
streamlit run app.py
```

---

## Free Cloud AI: Google Gemini (No Ollama Needed)

Configured via `.env` with a **1M token context window**:
```dotenv
LLM_PROVIDER=gemini
GEMINI_MODEL=gemini-3.1-flash-lite
GEMINI_API_KEY=<your_api_key>
```
Runs 100% free with near-instant streaming responses and full-document comprehension.

Use Python 3.10 to 3.12 (3.13+ may lack wheels for some libraries). The first run downloads the
embedding model (~90 MB). Optional extras:

| Want | Do |
|---|---|
| Scanned PDFs and images | `pip install -r requirements-ocr.txt` |
| FAISS for huge collections | `pip install -r requirements-optional.txt` (otherwise exact NumPy search is used) |
| Settings | `copy .env.example .env` and edit (every setting is optional) |

### Answer modes

| Mode | How to enable | Cost | Notes |
|---|---|---|---|
| **Free mode** (default) | nothing | free | Quotes the best-matching sentences with citations. Cannot rephrase or combine |
| **Built-in local model** | `LLM_PROVIDER=local` in `.env` | free | Small Qwen model, ~1 GB download once, runs on CPU |
| **Ollama** | install from ollama.com, `ollama pull llama3.2:3b` | free | Picked up automatically when running |
| **Claude** | `ANTHROPIC_API_KEY=...` in `.env` | paid | Best quality |

## Using it

1. Pick or create a **collection** in the sidebar.
2. Add sources: upload files, or paste a web page or YouTube link.
3. Ask questions. Open **Sources** under an answer to see the passages; the highlighted sentence is the closest match.
4. Tune **Search mode**, **Re-rank**, **Minimum relevance**, **Chunking** and **Chunk size** in the sidebar.
5. **Download chat** exports the conversation with sources. **Query log & analytics** lists weak matches.

Try it with the files in `sample_docs/`.

## Evaluating and improving retrieval

```bash
python evaluate.py --docs sample_docs --questions eval_questions.json            # one setup
python evaluate.py --docs sample_docs --questions eval_questions.json --grid     # compare chunk size x strategy x search mode
python evaluate.py --docs sample_docs --questions eval_questions.json --grid --rerank   # also the re-ranker
python evaluate.py --docs sample_docs --questions eval_questions.json --answers  # also score the written answers
```

Results are saved to `results/eval_results.md` and `.csv`. Metrics: **hit rate@k** (a correct chunk is in the
top k), **MRR** (how high the first correct chunk ranks), **abstention** (share of unanswerable questions
correctly refused), and with `--answers`: **support** (how closely answer sentences match the retrieved text).

The bundled dataset is small (3 short documents, 24 answerable and 4 unanswerable questions), so differences
between setups will be small. For meaningful numbers, use **your own longer documents** and write 30+ questions
in the same format. Then paste your results table here:

<!-- Replace with the table from results/eval_results.md after running on your documents -->

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use a fake embedder, so they need no model downloads or API keys and run in seconds. CI runs them
on every push (`.github/workflows/tests.yml`).

## Docker

```bash
docker build -t docchat .
docker run -p 8501:8501 -v docchat-data:/home/user/app/index docchat
```

Open http://localhost:8501. To enable Claude, add `-e ANTHROPIC_API_KEY=...`; `-e LLM_PROVIDER=local`
enables the built-in free model.

## Deploying

**Hugging Face Spaces (free, works with the Dockerfile).** Create a Space with the *Docker* SDK, push this
folder, and put this block at the very top of the Space's `README.md`:

```yaml
---
title: DocChat
sdk: docker
app_port: 8501
---
```

**Streamlit Community Cloud.** Push to GitHub, create an app pointing at `app.py`, and add any keys under
*Secrets*. The free tier has limited memory, so keep re-ranking off or choose the Docker route.

Notes for any public deployment: uploaded files and `index/` are not permanent on free hosts, anyone with the
link can use the app, and the query log stores questions on the server (set `QUERY_LOG=` to disable it).
The URL fetcher refuses private and local network addresses.

## Project layout

```
app.py                  Streamlit interface
evaluate.py             retrieval and answer evaluation
rag/loader.py           files -> pages (PDF, DOCX, TXT, MD, images)
rag/ocr.py              OCR for scans and images (optional)
rag/web.py              web pages and YouTube transcripts
rag/chunking.py         fixed and paragraph chunking
rag/bm25.py             keyword search
rag/vectorstore.py      embeddings, hybrid search, persistence
rag/reranker.py         cross-encoder re-ranking (optional)
rag/extractive.py       free-mode answers and sentence highlighting
rag/generator.py        language model backends with streaming
rag/fulldoc.py          deep read: whole-document prompts, briefs, notes, text cleaning
rag/pipeline.py         ties everything together
rag/library.py          collections
rag/logger.py           query log and analytics
rag/export.py           chat export
tests/                  pytest suite
sample_docs/            three short demo documents
eval_questions.json     demo evaluation questions
```

## Ideas to extend it

- Evaluate answers with an LLM judge and track faithfulness over time
- Per-user collections and login for multi-user deployments
- Table and image understanding inside PDFs
- Query expansion and a larger embedding model
