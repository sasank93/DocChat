"""Text-to-Speech engine for Audio Overviews and Podcasts.

Uses edge-tts (free, Microsoft neural voices) with distinct voice profiles for Alex & Sam.
Supports asynchronous synthesis, multi-track generation, and safe fallbacks.
"""

from __future__ import annotations

import asyncio
import io
import os
import tempfile
from pathlib import Path
from typing import Callable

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

    async def _synth_single(self, text: str, voice: str) -> bytes:
        import edge_tts

        communicate = edge_tts.Communicate(text, voice)
        buffer = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buffer.write(chunk["data"])
        return buffer.getvalue()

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
        """Synthesize podcast audio. Tries cloud neural voices first; falls back to local SAPI5."""
        if not segments:
            return b"", "audio/mp3"

        # 1. Try edge-tts with a quick timeout (avoids long network stalls)
        if available():
            try:
                async def _try_edge():
                    chunks = []
                    for seg in segments:
                        voice = self.voice_for(seg.speaker)
                        raw = await self._synth_single(seg.text, voice)
                        if raw:
                            chunks.append(raw)
                    return chunks

                chunks = await asyncio.wait_for(_try_edge(), timeout=6.0)
                if chunks:
                    combined = bytearray()
                    for c in chunks:
                        combined.extend(c)
                    return bytes(combined), "audio/mp3"
            except Exception as exc:
                print(f"[TTS] Cloud voice unavailable ({exc}), using local speech synthesizer...")

        # 2. Local fallback using Windows SAPI5 (pyttsx3) in a single pass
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
            print(f"[TTS] Local SAPI5 failed: {exc2}")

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
