"""Text-to-Speech engine for Audio Overviews and Podcasts.

Uses edge-tts (free, Microsoft neural voices) with distinct voice profiles for Alex & Sam.
Supports asynchronous synthesis, multi-track generation, and safe fallbacks.
"""

from __future__ import annotations

import asyncio
import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Callable

import requests

from .podcast import PodcastSegment

# High quality edge-tts neural voices
DEFAULT_VOICES = {
    "Alex": "en-US-GuyNeural",     # Friendly, clear, warm male voice
    "Sam": "en-US-JennyNeural",    # Engaging, articulate, natural female voice
    "Solo": "en-US-AriaNeural",    # Professional narrator
}


def available() -> bool:
    """Check if edge-tts is installed and ready."""
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False


class TTSEngine:
    """Synthesizes dialogue segments into MP3 audio tracks."""

    def __init__(self, voices: dict[str, str] | None = None):
        self.voices = voices or DEFAULT_VOICES

    def voice_for(self, speaker: str) -> str:
        for key, v in self.voices.items():
            if key.lower() == speaker.lower():
                return v
        return self.voices.get("Alex", "en-US-GuyNeural")

    async def _synth_single(self, text: str, voice: str, retries: int = 2) -> bytes:
        import edge_tts

        clean = (text or "").strip()
        if not clean:
            return b""
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                communicate = edge_tts.Communicate(clean, voice)
                buffer = io.BytesIO()
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        buffer.write(chunk["data"])
                data = buffer.getvalue()
                if data:
                    return data
            except Exception as exc:
                last_exc = exc
                if attempt < retries:
                    await asyncio.sleep(0.4 * (attempt + 1))
        if last_exc:
            raise last_exc
        return b""

    def _synth_gemini_tts(self, segments: list[PodcastSegment]) -> tuple[bytes, str]:
        """Multi-speaker Gemini TTS fallback (works on Linux/cloud even if edge-tts is blocked)."""
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            return b"", "audio/wav"

        speakers_seen: list[str] = []
        content_items: list[dict] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            speaker = (seg.speaker or "Alex").strip()
            if speaker not in speakers_seen:
                speakers_seen.append(speaker)
            item: dict = {
                "type": "text",
                "text": text,
                "annotations": [{"type": "speech_metadata", "speaker": speaker}],
            }
            content_items.append(item)

        if not content_items:
            return b"", "audio/wav"

        voice_pool = ["Puck", "Kore", "Charon", "Aoede"]
        model = os.getenv("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts").strip()
        url = "https://generativelanguage.googleapis.com/v1beta/interactions"
        headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}

        if len(speakers_seen) == 1:
            speech_config: object = [{"voice": voice_pool[0]}]
            for item in content_items:
                item.pop("annotations", None)
        else:
            # Gemini multi-speaker supports 2 primary hosts cleanly; map extras if any
            hosts = speakers_seen[:2]
            host_set = set(hosts)
            for item in content_items:
                ann = item["annotations"][0]
                if ann["speaker"] not in host_set:
                    ann["speaker"] = hosts[0]
            speech_config = {
                "speakers": [
                    {"speaker": name, "voice": voice_pool[i % len(voice_pool)]}
                    for i, name in enumerate(hosts)
                ]
            }

        payload = {
            "model": model,
            "input": [{"type": "user_input", "content": content_items}],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": speech_config},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"Gemini TTS HTTP {resp.status_code}: {resp.text[:200]}")

        data = resp.json()
        for step in data.get("steps") or []:
            for part in step.get("content") or []:
                if part.get("type") == "audio" and part.get("data"):
                    return base64.b64decode(part["data"]), part.get("mime_type") or "audio/wav"
        for part in data.get("outputs") or []:
            if part.get("type") == "audio" and part.get("data"):
                return base64.b64decode(part["data"]), part.get("mime_type") or "audio/wav"
        return b"", "audio/wav"

    def synthesize_segment(self, text: str, speaker: str = "Alex") -> bytes:
        """Synthesize a single text piece using the speaker's assigned voice."""
        if not available():
            raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")
        voice = self.voice_for(speaker)
        return asyncio.run(self._synth_single(text, voice))

    async def _synth_segments_async(
        self,
        segments: list[PodcastSegment],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[bytes]:
        audio_chunks: list[bytes] = []
        total = len(segments)
        for idx, seg in enumerate(segments, start=1):
            voice = self.voice_for(seg.speaker)
            raw = await self._synth_single(seg.text, voice)
            audio_chunks.append(raw)
            if progress_cb:
                progress_cb(idx, total)
        return audio_chunks

    async def synthesize_with_fallback(
        self,
        segments: list[PodcastSegment],
    ) -> tuple[bytes, str]:
        """Synthesize podcast audio: concurrent edge-tts -> Gemini TTS -> local SAPI5."""
        if not segments:
            return b"", "audio/mp3"

        # 1. Try edge-tts concurrently (bounded pool + realistic cloud timeout)
        if available():
            try:
                sem = asyncio.Semaphore(4)

                async def _one(seg: PodcastSegment) -> bytes:
                    async with sem:
                        return await self._synth_single(seg.text, self.voice_for(seg.speaker))

                chunks = await asyncio.wait_for(
                    asyncio.gather(*(_one(seg) for seg in segments)),
                    timeout=45.0,
                )
                combined = b"".join(c for c in chunks if c)
                if combined:
                    return combined, "audio/mp3"
            except Exception as exc:
                print(f"[TTS] edge-tts unavailable ({type(exc).__name__}: {exc}), trying Gemini TTS...", flush=True)

        # 2. Cloud-safe fallback: Gemini multi-speaker TTS (returns WAV)
        try:
            data, mime = await asyncio.to_thread(self._synth_gemini_tts, segments)
            if data:
                return data, mime
        except Exception as exc_g:
            print(f"[TTS] Gemini TTS unavailable ({type(exc_g).__name__}: {exc_g}), trying local SAPI5...", flush=True)

        # 3. Local fallback using Windows SAPI5 (pyttsx3) in a single pass
        try:
            import pyttsx3
            lines = [f"{seg.speaker}: {seg.text}" for seg in segments]
            full_text = " ... ".join(lines)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp_path = tf.name

            eng = pyttsx3.init()
            eng.setProperty("rate", 165)
            voices = eng.getProperty("voices")
            if voices:
                eng.setProperty("voice", voices[0].id)
            eng.save_to_file(full_text, tmp_path)
            eng.runAndWait()

            with open(tmp_path, "rb") as f:
                data = f.read()

            try:
                os.unlink(tmp_path)
            except Exception:
                pass

            if data:
                return data, "audio/wav"
        except Exception as exc2:
            print(f"[TTS] Local SAPI5 failed: {exc2}", flush=True)

        return b"", "audio/mp3"

    async def synthesize_all_async(
        self,
        segments: list[PodcastSegment],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> bytes:
        """Synthesize all podcast segments concurrently and join them into a single MP3 file."""
        if not available():
            raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")
        if not segments:
            return b""

        tasks = [self._synth_single(seg.text, self.voice_for(seg.speaker)) for seg in segments]
        chunks = await asyncio.gather(*tasks)

        combined = bytearray()
        for c in chunks:
            combined.extend(c)
        return bytes(combined)

    def synthesize_all(
        self,
        segments: list[PodcastSegment],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> bytes:
        """Synthesize all podcast segments. Safe whether an event loop is running or not."""
        if not available():
            raise RuntimeError("edge-tts is not installed. Run: pip install edge-tts")
        if not segments:
            return b""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(lambda: asyncio.run(self.synthesize_all_async(segments, progress_cb))).result()
        else:
            return asyncio.run(self.synthesize_all_async(segments, progress_cb))
