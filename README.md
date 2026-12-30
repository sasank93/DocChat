# DocChat (aiohttp)

**Live Demo:** [https://docchat-9pab.onrender.com/](https://docchat-9pab.onrender.com/) · [Open Workspace](https://docchat-9pab.onrender.com/app)

NotebookLM-style document intelligence web app built with pure Python (`aiohttp`), hybrid RAG search, inline citations, study studio, and Audio Overview podcasts.

## Routes
- `/` and `/landing` — landing page (`landing_page.html`)
- `/app` — 3-panel workspace (`gui.py`)
- `/health` — health check endpoint

## Run locally
```bash
pip install -r requirements-render.txt
# set GEMINI_API_KEY, LLM_PROVIDER=gemini, EMBEDDING_PROVIDER=gemini in .env
python gui.py
```

## Deploy free on Render
Uses `render.yaml` (`plan: free`, 512 MB RAM, no credit card, PyTorch-free via Gemini REST embeddings).
Set `GEMINI_API_KEY` in Render environment variables when prompted.
