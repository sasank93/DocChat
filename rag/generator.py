"""Steps 7 & 8 - PROMPT and GENERATE: ask a language model to answer from the retrieved text.

Backends (all can stream the answer word by word):
  * anthropic - Claude API, best quality, needs a key and credits
  * ollama    - free, runs an open-source model via the Ollama app
  * local     - free, runs a small open-source model inside this Python process
  * none      - no model: the pipeline shows the best-matching sentences instead

LLM_PROVIDER=auto picks Claude if ANTHROPIC_API_KEY is set, otherwise Ollama if it
is running, otherwise none. Force one with LLM_PROVIDER=local|ollama|anthropic|none.

The prompt is what keeps the bot honest: it may only use the numbered excerpts,
must cite them, and must admit when the answer isn't there.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Iterator

import requests
from dotenv import load_dotenv

from .chunking import Chunk

SYSTEM_PROMPT = """You are DocChat, a clear and precise document intelligence assistant that answers questions using ONLY the provided numbered context excerpts.

Answer structure rules:
1. Exactly one bold summary sentence that directly answers the question.
2. A "### How it works" heading followed by 3 to 5 short, informative bullet points.
3. A short "### Example" line when useful or illustrated in the context.
4. Never write long paragraphs. Keep each bullet point under two lines.
5. Cite the excerpts you relied on inline, like [1] or [2][3].
6. If the excerpts do not contain the answer, reply exactly: "I couldn't find that in the uploaded documents."
"""

REWRITE_PROMPT = """Rewrite the user's last message as a single standalone question that makes sense without the earlier conversation (resolve pronouns like "he", "it", "that").
If it is already standalone, return it unchanged. Output only the question, nothing else."""


def _clean_history(history: list[dict], limit: int = 6) -> list[dict]:
    """Keep the last few turns, making sure the list starts with a user message."""
    recent = [{"role": m["role"], "content": m["content"]} for m in history[-limit:]]
    while recent and recent[0]["role"] != "user":
        recent.pop(0)
    return recent


def build_messages(question: str, passages: list[Chunk], history: list[dict], max_context_chars: int = 10000) -> list[dict]:
    context_parts = []
    total_len = 0
    for i, c in enumerate(passages, start=1):
        snippet = f"[{i}] (source: {c.source}, {c.unit} {c.page})\n{c.text}"
        if total_len + len(snippet) > max_context_chars and i > 2:
            remaining = max_context_chars - total_len
            if remaining > 200:
                context_parts.append(snippet[:remaining] + "...")
            break
        context_parts.append(snippet)
        total_len += len(snippet)

    context = "\n\n".join(context_parts)
    return _clean_history(history) + [
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    ]


class Generator:
    def __init__(self):
        env_file = Path(__file__).resolve().parents[1] / ".env"
        load_dotenv(dotenv_path=env_file)
        load_dotenv()
        self.preference = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        self.claude_model = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.local_model = os.getenv("LOCAL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
        self.gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()
        # Fallback models tried automatically when the primary returns 503/429
        self.fallback_models = [
            "gemini-flash-lite-latest",
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
        ]
        self._local = None  # transformers pipeline, loaded on first use

        self.client = None  # Anthropic client, created only if a key exists
        key = os.getenv("ANTHROPIC_API_KEY")
        if key and self.preference in ("auto", "anthropic"):
            import anthropic

            self.client = anthropic.Anthropic(api_key=key)

        self._ollama_checked_at = 0.0
        self._ollama_ok = False
        self._ollama_msg = ""
        self._answer_cache: dict[str, str] = {}

    # ---- which backend is usable right now? ----------------------------------
    def _ollama_available(self) -> bool:
        """Ping the local Ollama server (result cached for 5 seconds)."""
        now = time.time()
        if now - self._ollama_checked_at < 5:
            return self._ollama_ok
        self._ollama_checked_at = now
        self._ollama_ok = False
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=1.5)
            r.raise_for_status()
            names = [m.get("name", "") for m in r.json().get("models", [])]
            wanted = self.ollama_model
            found = any(
                n == wanted
                or n == f"{wanted}:latest"
                or (":" not in wanted and n.split(":")[0] == wanted)
                for n in names
            )
            if found:
                self._ollama_ok, self._ollama_msg = True, ""
            else:
                self._ollama_msg = (
                    f"Ollama is running but the model '{wanted}' is not downloaded. "
                    f"Run: ollama pull {wanted}"
                )
        except (requests.RequestException, ValueError):
            self._ollama_msg = (
                "Ollama is not running. Install it from ollama.com, open it, "
                f"then run: ollama pull {self.ollama_model}"
            )
        return self._ollama_ok

    @property
    def provider(self) -> str:
        """'gemini', 'anthropic', 'ollama', 'local' or 'none'."""
        if self.preference == "none":
            return "none"
        if self.preference in ("auto", "gemini") and self.gemini_key:
            return "gemini"
        if self.preference == "local":
            return "local"  # built-in model via transformers: free, no Ollama, no key
        if self.client is not None:
            return "anthropic"
        if self.preference in ("auto", "ollama") and self._ollama_available():
            return "ollama"
        return "none"

    @property
    def enabled(self) -> bool:
        return self.provider != "none"

    def describe(self) -> str:
        p = self.provider
        if p == "gemini":
            return f"Google Gemini ({self.gemini_model}, free cloud)"
        if p == "anthropic":
            return f"Claude ({self.claude_model})"
        if p == "ollama":
            return f"Ollama ({self.ollama_model}, local and free)"
        if p == "local":
            return f"built-in local model ({self.local_model}, free)"
        return "no language model"

    def status_hint(self) -> str:
        """Explains how to turn on written answers when no model is available."""
        if self.preference == "none":
            return "The language model is disabled (LLM_PROVIDER=none)."
        if self.preference == "anthropic":
            return "LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set."
        if self.preference == "ollama":
            self._ollama_available()
            return self._ollama_msg or "Ollama is not available."
        return (
            "For written answers, set LLM_PROVIDER=local in your .env file "
            "(free built-in model), or run Ollama."
        )

    # ---- one call, any backend -------------------------------------------------
    def _ollama_payload(self, system: str, messages: list[dict], max_tokens: int, stream: bool) -> dict:
        return {
            "model": self.ollama_model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": stream,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.2,
                "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384")),  # room for whole documents
            },
        }

    def _load_local(self):
        if self._local is None:
            from transformers import pipeline

            self._local = pipeline("text-generation", model=self.local_model)
        return self._local

    @staticmethod
    def _system(provider: str, system: str, cache_prefix: str | None):
        """System prompt, plus an optional big shared prefix (the documents).

        Claude can cache the prefix, so follow-up questions on the same documents are
        much cheaper and faster. Other backends just get it appended to the prompt.
        """
        if not cache_prefix:
            return system
        if provider == "anthropic":
            return [
                {"type": "text", "text": system},
                {"type": "text", "text": cache_prefix, "cache_control": {"type": "ephemeral"}},
            ]
        return system + "\n\n" + cache_prefix

    def _gemini_payload(self, system: str, messages: list[dict], max_tokens: int) -> dict:
        contents = []
        for m in messages:
            role = "user" if m["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": m["content"]}]})
        return {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": max_tokens,
                "temperature": 0.2,
            },
        }

    def _gemini_request(self, url: str, payload: dict, stream: bool = False, max_retries: int = 3):
        """Execute Gemini request with multi-model fallback on 503/429.

        Tries the primary model first (3 retries with backoff), then each
        fallback model in turn. This ensures the user always gets an answer
        even when one Gemini endpoint is temporarily overloaded.
        """
        import urllib3

        # Build ordered list of models to try: primary first, then fallbacks
        primary_model = self.gemini_model
        models_to_try = [primary_model] + [
            m for m in self.fallback_models if m != primary_model
        ]

        last_error = None
        for model in models_to_try:
            # Swap the model name in the URL for each attempt
            model_url = re.sub(
                r"models/[^:]+:",
                f"models/{model}:",
                url,
            )
            for attempt in range(max_retries):
                verify = False if attempt == 2 else True
                if not verify:
                    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                try:
                    r = requests.post(model_url, json=payload, stream=stream, timeout=120, verify=verify)
                    if r.status_code == 200:
                        return r
                    if r.status_code in (429, 500, 503):
                        delay = 1.5 * (2 ** attempt)
                        time.sleep(delay)
                        continue
                    if r.status_code == 404:
                        # Model not available; skip to next fallback immediately
                        break
                    r.raise_for_status()
                    return r
                except (requests.exceptions.Timeout, requests.exceptions.ReadTimeout, requests.exceptions.ConnectTimeout) as e:
                    last_error = e
                    delay = 1.0 * (2 ** attempt)
                    time.sleep(delay)
                except (requests.exceptions.SSLError, requests.exceptions.ConnectionError) as e:
                    last_error = e
                    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                    time.sleep(1.0)
                except Exception as e:
                    last_error = e
                    break

        if isinstance(last_error, (requests.exceptions.Timeout, requests.exceptions.ReadTimeout)):
            raise TimeoutError("Gemini took too long to reply. Your question is saved.")
        if last_error:
            raise last_error
        raise RuntimeError("Gemini request failed after retries.")

    def _chat(self, system: str, messages: list[dict], max_tokens: int, cache_prefix: str | None = None) -> str:
        provider = self.provider
        if cache_prefix:
            system = self._system(provider, system, cache_prefix)

        # Check answer cache to conserve quota
        cache_key = json.dumps([system, messages, max_tokens], sort_keys=True)
        if cache_key in self._answer_cache:
            return self._answer_cache[cache_key]

        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:generateContent?key={self.gemini_key}"
            payload = self._gemini_payload(system, messages, max_tokens)
            r = self._gemini_request(url, payload, stream=False)
            res = r.json()
            ans = res["candidates"][0]["content"]["parts"][0]["text"].strip()
            self._answer_cache[cache_key] = ans
            return ans
        if provider == "anthropic":
            resp = self.client.messages.create(
                model=self.claude_model, max_tokens=max_tokens, system=system, messages=messages
            )
            ans = resp.content[0].text.strip()
            self._answer_cache[cache_key] = ans
            return ans
        if provider == "local":
            chat = [{"role": "system", "content": system}] + messages
            out = self._load_local()(chat, max_new_tokens=max_tokens, do_sample=False)
            ans = out[0]["generated_text"][-1]["content"].strip()
            self._answer_cache[cache_key] = ans
            return ans
        if provider == "ollama":
            # Generous timeout: the first request has to load the model into memory.
            r = requests.post(
                f"{self.ollama_url}/api/chat",
                json=self._ollama_payload(system, messages, max_tokens, False),
                timeout=300,
            )
            r.raise_for_status()
            ans = r.json()["message"]["content"].strip()
            self._answer_cache[cache_key] = ans
            return ans
        raise RuntimeError("No language model is available.")

    def _stream_chat(
        self, system: str, messages: list[dict], max_tokens: int, cache_prefix: str | None = None
    ) -> Iterator[str]:
        """Yield the answer in small pieces as the model produces it."""
        provider = self.provider
        if cache_prefix:
            system = self._system(provider, system, cache_prefix)

        # Check answer cache to conserve quota
        cache_key = json.dumps([system, messages, max_tokens], sort_keys=True)
        if cache_key in self._answer_cache:
            cached_text = self._answer_cache[cache_key]
            # Yield cached answer in comfortable chunks
            words = cached_text.split(" ")
            for i in range(0, len(words), 3):
                chunk = " ".join(words[i:i+3])
                if i + 3 < len(words):
                    chunk += " "
                yield chunk
            return

        full_pieces = []
        if provider == "gemini":
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.gemini_model}:streamGenerateContent?alt=sse&key={self.gemini_key}"
            payload = self._gemini_payload(system, messages, max_tokens)
            with self._gemini_request(url, payload, stream=True) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    decoded = line.decode("utf-8") if isinstance(line, bytes) else line
                    if decoded.startswith("data: "):
                        data = json.loads(decoded[6:])
                        try:
                            piece = data["candidates"][0]["content"]["parts"][0]["text"]
                            if piece:
                                full_pieces.append(piece)
                                yield piece
                        except (KeyError, IndexError):
                            continue
            if full_pieces:
                self._answer_cache[cache_key] = "".join(full_pieces)
        elif provider == "anthropic":
            with self.client.messages.stream(
                model=self.claude_model, max_tokens=max_tokens, system=system, messages=messages
            ) as stream:
                for text in stream.text_stream:
                    full_pieces.append(text)
                    yield text
            if full_pieces:
                self._answer_cache[cache_key] = "".join(full_pieces)
        elif provider == "ollama":
            with requests.post(
                f"{self.ollama_url}/api/chat",
                json=self._ollama_payload(system, messages, max_tokens, True),
                stream=True,
                timeout=300,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        full_pieces.append(piece)
                        yield piece
                    if data.get("done"):
                        break
            if full_pieces:
                self._answer_cache[cache_key] = "".join(full_pieces)
        elif provider == "local":
            from threading import Thread

            from transformers import TextIteratorStreamer

            pipe = self._load_local()
            chat = [{"role": "system", "content": system}] + messages
            prompt = pipe.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            inputs = pipe.tokenizer(prompt, return_tensors="pt").to(pipe.model.device)
            streamer = TextIteratorStreamer(pipe.tokenizer, skip_prompt=True, skip_special_tokens=True)
            thread = Thread(
                target=pipe.model.generate,
                kwargs={**inputs, "max_new_tokens": max_tokens, "do_sample": False, "streamer": streamer},
            )
            thread.start()
            try:
                for piece in streamer:
                    yield piece
            finally:
                thread.join()
        else:
            raise RuntimeError("No language model is available.")

    # ---- RAG steps -----------------------------------------------------------------
    def rewrite_question(self, question: str, history: list[dict]) -> str:
        """Turn a follow-up like 'how old is he?' into a standalone search query."""
        history = _clean_history(history)
        if not history or not self.enabled:
            return question
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
        try:
            text = self._chat(
                REWRITE_PROMPT,
                [{"role": "user", "content": f"Conversation:\n{convo}\n\nLast message: {question}"}],
                150,
            )
            text = text.splitlines()[0].strip().strip('"') if text else ""
            return text if 0 < len(text) <= 300 else question
        except Exception:
            return question  # never fail the whole answer because of the rewrite step

    def answer(self, question: str, passages: list[Chunk], history: list[dict]) -> str:
        return self._chat(SYSTEM_PROMPT, build_messages(question, passages, history), 1024)

    def answer_stream(self, question: str, passages: list[Chunk], history: list[dict]) -> Iterator[str]:
        yield from self._stream_chat(SYSTEM_PROMPT, build_messages(question, passages, history), 1024)
