"""Load web pages and YouTube transcripts as sources.

Safety: fetching a URL for the user is a classic "server-side request forgery"
risk if the app is ever deployed, so we refuse private / local addresses and
re-check every redirect.
"""

from __future__ import annotations

import ipaddress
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


def load_youtube(video_id: str, languages: tuple[str, ...] = ("en", "hi")) -> list[Page]:
    """Fetch the transcript and group it into one page per minute of video."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        raise ValueError("YouTube support is not installed. Run: pip install youtube-transcript-api")

    snippets = []

    # 1. Try instance fetch / list methods (v1.0+)
    try:
        api = YouTubeTranscriptApi()
        try:
            fetched = api.fetch(video_id, languages=list(languages))
            snippets = [(s.start, s.text) for s in fetched]
        except Exception:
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
            except Exception:
                pass
    except Exception:
        pass

    # 2. Try legacy static method
    if not snippets:
        try:
            data = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
            snippets = [(d["start"], d["text"]) for d in data]
        except Exception:
            pass

    # 3. Fallback: Extract video title and description if captions are disabled
    if not snippets:
        try:
            resp = requests.get(f"https://www.youtube.com/watch?v={video_id}", headers=HEADERS, timeout=10)
            if resp.status_code == 200:
                html = resp.text
                title_match = re.search(r"<title>(.*?)</title>", html)
                title = title_match.group(1).replace(" - YouTube", "") if title_match else f"YouTube {video_id}"
                desc_match = re.search(r'"shortDescription":"(.*?)"', html)
                desc = desc_match.group(1).encode().decode("unicode_escape", errors="ignore") if desc_match else ""
                if desc or title:
                    return [Page(f"Video Title: {title}\n\nDescription:\n{desc}", f"YouTube {video_id}", 1, "video")]
        except Exception:
            pass

        raise ValueError(
            f"Could not get a transcript for YouTube video '{video_id}'. "
            "This video does not have closed captions (CC) enabled. "
            "Tip: Try a video with subtitles enabled, or upload a PDF/web link."
        )

    minutes: dict[int, list[str]] = {}
    for start, text in snippets:
        minutes.setdefault(int(start // 60) + 1, []).append(text.replace("\n", " "))
    return [Page(" ".join(parts), f"YouTube {video_id}", minute, "min")
            for minute, parts in sorted(minutes.items())]


def load_url(url: str) -> list[Page]:
    url = url.strip()
    video_id = extract_youtube_id(url)
    return load_youtube(video_id) if video_id else load_website(url)
