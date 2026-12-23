"""Load web pages and YouTube transcripts as sources.

Safety: fetching a URL for the user is a classic "server-side request forgery"
risk if the app is ever deployed, so we refuse private / local addresses and
re-check every redirect.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from urllib.parse import urljoin, urlparse

import requests

from .loader import Page

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; DocChat/1.0)"}
MAX_BYTES = 5_000_000
MAX_REDIRECTS = 4

_YT_PATTERNS = [
    r"youtu\.be/([\w-]{11})",
    r"youtube\.com/watch\?(?:[^#]*&)?v=([\w-]{11})",
    r"youtube\.com/(?:shorts|embed|live)/([\w-]{11})",
]


def extract_youtube_id(url: str) -> str | None:
    for pattern in _YT_PATTERNS:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def assert_public_url(url: str) -> None:
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter a full URL starting with http:// or https://")
    try:
        infos = socket.getaddrinfo(parts.hostname, None)
    except socket.gaierror:
        raise ValueError(f"Could not find the website '{parts.hostname}'")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise ValueError("Refusing to fetch private or local network addresses")


def fetch_html(url: str) -> tuple[str, str]:
    """Download a page (following a few safe redirects). Returns (html, final_url)."""
    for _ in range(MAX_REDIRECTS + 1):
        assert_public_url(url)
        resp = requests.get(url, headers=HEADERS, timeout=15, allow_redirects=False, stream=True)
        if 300 <= resp.status_code < 400 and resp.headers.get("Location"):
            url = urljoin(url, resp.headers["Location"])
            continue
        resp.raise_for_status()
        kind = resp.headers.get("Content-Type", "")
        if "html" not in kind and "text" not in kind:
            raise ValueError(f"That link is not a web page (content type: {kind or 'unknown'})")
        body = b""
        for part in resp.iter_content(65536):
            body += part
            if len(body) > MAX_BYTES:
                break
        return body.decode(resp.encoding or "utf-8", errors="ignore"), url
    raise ValueError("Too many redirects")


def html_to_text(html: str) -> tuple[str, str]:
    """Extract (title, readable text) with paragraphs separated by blank lines."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()

    blocks: list[str] = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote"]):
        if el.name in ("li", "blockquote") and el.find(["p", "li"]):
            continue  # its inner paragraphs are collected on their own
        text = el.get_text(" ", strip=True)
        if len(text) < 3:
            continue
        blocks.append(("## " + text) if el.name in ("h1", "h2", "h3", "h4") else text)
    text = "\n\n".join(blocks) if blocks else re.sub(r"\n\s*\n+", "\n\n", soup.get_text("\n", strip=True))
    return title, text


def load_website(url: str) -> list[Page]:
    html, final_url = fetch_html(url)
    _, text = html_to_text(html)
    if len(text) < 200:
        raise ValueError(
            "Could not extract readable text from that page. "
            "It may need JavaScript or a login to display its content."
        )
    parts = urlparse(final_url)
    source = (parts.netloc + parts.path).rstrip("/")[:80]
    return [Page(text, source, 1)]


def _parse_gemini_video_pages(text: str, video_id: str) -> list[Page]:
    """Split Gemini's timestamped YouTube output into minute-indexed Pages."""
    source = f"YouTube {video_id}"
    ts_re = re.compile(r"(?:^|\n)\s*(?:#{1,4}\s*|[-*•]\s+)?\**\s*\[?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]?\**\s*[-:–—]?\s*")
    matches = list(ts_re.finditer(text))
    if len(matches) < 2:
        return [Page(text.strip(), source, 1, "video")]

    minutes: dict[int, list[str]] = {}
    preamble = text[: matches[0].start()].strip()
    if preamble:
        minutes.setdefault(1, []).append(preamble)

    for idx, m in enumerate(matches):
        hours = int(m.group(1) or 0)
        mins = int(m.group(2))
        total_min = max(1, hours * 60 + mins + 1)
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[m.start() : end].strip()
        if body:
            minutes.setdefault(total_min, []).append(body)

    return [Page("\n\n".join(parts), source, minute, "min") for minute, parts in sorted(minutes.items())]


def _load_youtube_with_gemini(video_id: str) -> tuple[list[Page], str]:
    """Ask Gemini to watch a public YouTube URL directly (bypasses captions & IP blocks)."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return [], "GEMINI_API_KEY is not set."

    primary = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()
    models = [primary] + [
        m for m in ("gemini-flash-lite-latest", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite") if m != primary
    ]
    yt_url = f"https://www.youtube.com/watch?v={video_id}"
    prompt = (
        "Watch and listen to this entire YouTube video carefully. Produce a thorough, faithful, "
        "well-structured knowledge document of everything taught or discussed in the video so a user "
        "can ask detailed questions about any part of it.\n\n"
        "Requirements:\n"
        "- Organize chronologically using [MM:SS] timestamps (or [HH:MM:SS] for videos over 1 hour), "
        "covering each section and key point.\n"
        "- Include the video's title/topic at the top.\n"
        "- Preserve important definitions, explanations, steps, examples, formulas, code concepts, "
        "names, numbers, and conclusions.\n"
        "- Write clearly in plain Markdown; do NOT invent facts not present in the video."
    )
    payload = {
        "contents": [{
            "parts": [
                {"file_data": {"file_uri": yt_url}},
                {"text": prompt},
            ]
        }],
        "generationConfig": {"maxOutputTokens": 4096, "temperature": 0.2},
    }
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

    last_err = ""
    for model in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=90)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
                text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
                if text and len(text) >= 80:
                    return _parse_gemini_video_pages(text, video_id), ""
                last_err = f"{model} returned an empty response."
            else:
                detail = resp.text[:200]
                last_err = f"{model} HTTP {resp.status_code}: {detail}"
                if resp.status_code in (400, 403, 404) and "not found" not in detail.lower() and "quota" not in detail.lower():
                    # e.g., private/unlisted/unsupported video or invalid API key
                    break
        except Exception as exc:
            last_err = f"{model}: {exc}"
    return [], last_err


def load_youtube(video_id: str, languages: tuple[str, ...] = ("en", "hi")) -> list[Page]:
    """Fetch the transcript (or analyze via Gemini if captions/YouTube are blocked)."""
    snippets = []
    transcript_err = ""

    # 1. Try youtube-transcript-api (instant when available)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        YouTubeTranscriptApi = None
        transcript_err = "youtube-transcript-api is not installed"

    if YouTubeTranscriptApi is not None:
        try:
            api = YouTubeTranscriptApi()
            try:
                fetched = api.fetch(video_id, languages=list(languages))
                snippets = [(s.start, s.text) for s in fetched]
            except Exception as exc:
                transcript_err = f"{type(exc).__name__}: {exc}"
                try:
                    t_list = api.list(video_id)
                    picked_t = None
                    for lang in languages:
                        try:
                            picked_t = t_list.find_transcript([lang])
                            break
                        except Exception:
                            pass
                    if not picked_t:
                        for t in t_list:
                            try:
                                picked_t = t.translate("en")
                                break
                            except Exception:
                                picked_t = t
                                break
                    if picked_t:
                        fetched = picked_t.fetch()
                        snippets = [
                            (s.start if hasattr(s, "start") else s.get("start", 0),
                             s.text if hasattr(s, "text") else s.get("text", ""))
                            for s in fetched
                        ]
                except Exception as exc2:
                    transcript_err = f"{type(exc2).__name__}: {exc2}"
        except Exception as exc:
            transcript_err = f"{type(exc).__name__}: {exc}"

        # 2. Try legacy static method
        if not snippets:
            try:
                data = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
                snippets = [(d["start"], d["text"]) for d in data]
            except Exception:
                pass

    if snippets:
        minutes: dict[int, list[str]] = {}
        for start, text in snippets:
            minutes.setdefault(int(start // 60) + 1, []).append(text.replace("\n", " "))
        return [Page(" ".join(parts), f"YouTube {video_id}", minute, "min")
                for minute, parts in sorted(minutes.items())]

    # 3. Fallback: Gemini native YouTube video understanding (works without captions & bypasses cloud IP blocks)
    gemini_pages, gemini_err = _load_youtube_with_gemini(video_id)
    if gemini_pages:
        return gemini_pages

    # 4. Last-resort fallback: Extract video title and description
    try:
        resp = requests.get(f"https://www.youtube.com/watch?v={video_id}", headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            html = resp.text
            title_match = re.search(r"<title>(.*?)</title>", html)
            title = title_match.group(1).replace(" - YouTube", "").strip() if title_match else ""
            desc_match = re.search(r'"shortDescription":"(.*?)"', html)
            desc = desc_match.group(1).encode().decode("unicode_escape", errors="ignore").strip() if desc_match else ""
            if desc:
                return [Page(f"Video Title: {title or f'YouTube {video_id}'}\n\nDescription:\n{desc}", f"YouTube {video_id}", 1, "video")]
    except Exception:
        pass

    reason = gemini_err or transcript_err or "unknown error"
    raise ValueError(
        f"Could not analyze YouTube video '{video_id}'. Make sure it is a public video (not private/unlisted). "
        f"Details: {reason[:220]}"
    )


def load_url(url: str) -> list[Page]:
    url = url.strip()
    video_id = extract_youtube_id(url)
    return load_youtube(video_id) if video_id else load_website(url)
