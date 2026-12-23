"""DocChat - Google NotebookLM styled pure-Python document intelligence platform.

Features:
- Three-panel NotebookLM design (Sources, Chat, Studio)
- Grounded RAG with dense-lexical hybrid search and inline citations
- Alex & Sam two-host podcast audio generator (Audio Overview)
- Study studio: Briefs, Outlines, FAQs, Timelines, Quizzes, Flashcards, Study plans
- Landing page at / and workspace at /app
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import urllib.parse
import webbrowser
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv

from rag import library
from rag.notes import NotesManager
from rag.pipeline import RAGPipeline, Retrieval
from rag.podcast import PODCAST_FORMATS, PodcastScriptGenerator
from rag.studyguide import StudyGuideGenerator
from rag.suggestions import QuestionSuggester
from rag.summaries import SUMMARY_TYPES, StudioGenerator
from rag.tts import TTSEngine, available as tts_available
from features import (
    ChatHistoryStore,
    DocSummaryCache,
    compute_accuracy_and_confidence,
    cross_search_retrieve,
    detect_language,
    render_markdown_pdf,
    search_within_sources,
)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
load_dotenv()
COLLECTION = "default"
pipe = RAGPipeline(index_dir=library.path_for(COLLECTION), collection=COLLECTION)
notes_mgr = NotesManager(library.path_for(COLLECTION))
suggester = QuestionSuggester(pipe.generator)
history_store = ChatHistoryStore(Path(library.path_for(COLLECTION)) / "chat_history.db")
summary_cache = DocSummaryCache(library.path_for(COLLECTION))


# ------------------------------------------------------------- HTML FRONTEND -
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DocChat &bull; Document Intelligence</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
    <script src="https://unpkg.com/lucide@latest"></script>
    <style>
        :root {
            --bg: #F0F4F9;
            --panel-bg: #FFFFFF;
            --surface-subtle: #F8FAFD;
            --input-bg: #FFFFFF;
            --hover-neutral: #E8EAED;
            --btn-disabled-bg: #D5D9DE;
            --btn-disabled-text: #8C9196;
            --send-disabled-bg: #E0E3E7;
            --text-primary: #1F1F1F;
            --text-secondary: #444746;
            --text-tertiary: #747775;
            --accent: #0B57D0;
            --accent-hover: #0842A0;
            --accent-tint: #E8F0FE;
            --accent-border: #D3E3FD;
            --accent-highlight: #A8C7FA;
            --border: #E0E3E7;
            --border-subtle: #ECEFF3;
            --amber-bg: #FEF7E0;
            --amber-border: #FEE75C;
            --amber-text: #7C4A03;
            --note-bg: #FEF7E0;
            --note-border: #FEE75C;
            --note-text: #3C4043;
            --highlight-bg: #FFF0A6;
            --highlight-text: #1F1F1F;
            --shadow-sm: 0 1px 3px rgba(0, 0, 0, 0.05);
            --shadow-md: 0 4px 14px rgba(11, 87, 208, 0.07);
            --shadow-lg: 0 10px 28px rgba(11, 87, 208, 0.12);
            --font-heading: 'Outfit', -apple-system, sans-serif;
            --font-body: 'Inter', -apple-system, sans-serif;
        }

        [data-theme="dark"] {
            --bg: #131314;
            --panel-bg: #1E1F20;
            --surface-subtle: #282A2C;
            --input-bg: #282A2C;
            --hover-neutral: #333537;
            --btn-disabled-bg: #3C4043;
            --btn-disabled-text: #8E918F;
            --send-disabled-bg: #333537;
            --text-primary: #E3E3E3;
            --text-secondary: #C4C7C5;
            --text-tertiary: #8E918F;
            --accent: #A8C7FA;
            --accent-hover: #D3E3FD;
            --accent-tint: rgba(168, 199, 250, 0.14);
            --accent-border: rgba(168, 199, 250, 0.28);
            --accent-highlight: #A8C7FA;
            --border: #333537;
            --border-subtle: #2C2D30;
            --amber-bg: #3A2E0D;
            --amber-border: #6B5416;
            --amber-text: #FDE293;
            --note-bg: #2C2714;
            --note-border: #5E4E1B;
            --note-text: #E3E3E3;
            --highlight-bg: #5B4A08;
            --highlight-text: #FFF8DC;
            --shadow-sm: 0 1px 4px rgba(0, 0, 0, 0.35);
            --shadow-md: 0 4px 14px rgba(0, 0, 0, 0.4);
            --shadow-lg: 0 12px 32px rgba(0, 0, 0, 0.55);
        }

        [data-theme="dark"] .btn-pill-primary,
        [data-theme="dark"] .btn-send-round.active,
        [data-theme="dark"] .citation-chip .chip-num {
            background: #1A73E8;
            color: #FFFFFF;
        }
        [data-theme="dark"] .btn-pill-primary:hover:not(:disabled),
        [data-theme="dark"] .btn-send-round.active:hover {
            background: #4285F4;
        }
        [data-theme="dark"] .notebook-title-wrap:hover {
            background: rgba(255, 255, 255, 0.06);
        }
        [data-theme="dark"] audio {
            filter: invert(0.88) hue-rotate(180deg);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: var(--font-body);
            background-color: var(--bg);
            color: var(--text-primary);
            height: 100vh;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            -webkit-font-smoothing: antialiased;
        }

        /* Focus Ring */
        :focus-visible {
            outline: 2px solid var(--accent);
            outline-offset: 2px;
        }

        /* Top Bar */
        .topbar {
            height: 56px;
            padding: 0 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-shrink: 0;
            background: var(--bg);
        }

        .topbar-left {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .logo {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            text-decoration: none;
            color: var(--text-primary);
        }

        .logo-icon {
            width: 32px;
            height: 32px;
            background: linear-gradient(135deg, var(--accent) 0%, #1A73E8 100%);
            border-radius: 9px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            box-shadow: 0 2px 8px rgba(11, 87, 208, 0.25);
        }

        .logo-text {
            font-family: var(--font-heading);
            font-weight: 700;
            font-size: 20px;
            letter-spacing: -0.02em;
            color: var(--text-primary);
        }

        .topbar-divider {
            width: 1px;
            height: 20px;
            background: var(--border);
        }

        .notebook-title-wrap {
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 4px 8px;
            border-radius: 8px;
            transition: background 0.15s ease;
        }
        .notebook-title-wrap:hover {
            background: rgba(0, 0, 0, 0.04);
        }

        .notebook-title {
            font-family: var(--font-heading);
            font-size: 15px;
            font-weight: 600;
            color: var(--text-primary);
            outline: none;
        }

        .topbar-right {
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Standard Buttons */
        .btn-pill-subtle {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 7px 16px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--panel-bg);
            color: var(--text-secondary);
            font-family: var(--font-heading);
            font-size: 13px;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .btn-pill-subtle:hover {
            background: var(--accent-tint);
            border-color: var(--accent-border);
            color: var(--accent);
        }
        .btn-pill-subtle:active {
            transform: scale(0.97);
        }

        .btn-icon-round {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            border: none;
            background: transparent;
            color: var(--text-secondary);
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            transition: background 0.15s ease, color 0.15s ease;
        }
        .btn-icon-round:hover {
            background: var(--hover-neutral);
            color: var(--text-primary);
        }

        .btn-pill-primary {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            padding: 9px 20px;
            border-radius: 9999px;
            border: none;
            background: var(--accent);
            color: #FFFFFF;
            font-family: var(--font-heading);
            font-size: 13px;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(11, 87, 208, 0.25);
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .btn-pill-primary:hover:not(:disabled) {
            background: var(--accent-hover);
            box-shadow: 0 4px 14px rgba(11, 87, 208, 0.35);
            transform: translateY(-1px);
        }
        .btn-pill-primary:active:not(:disabled) {
            transform: scale(0.97);
        }
        .btn-pill-primary:disabled {
            background: var(--btn-disabled-bg);
            color: var(--btn-disabled-text);
            box-shadow: none;
            cursor: not-allowed;
        }

        .btn-pill-outline {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            padding: 8px 18px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--panel-bg);
            color: var(--text-secondary);
            font-family: var(--font-heading);
            font-size: 13px;
            font-weight: 600;
            text-decoration: none;
            cursor: pointer;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .btn-pill-outline:hover {
            background: var(--accent-tint);
            border-color: var(--accent);
            color: var(--accent);
            transform: translateY(-1px);
        }
        .btn-pill-outline:active {
            transform: scale(0.97);
        }

        /* Workspace Grid (3-Panel Layout) */
        .workspace-grid {
            flex: 1;
            display: grid;
            grid-template-columns: 300px 1fr 300px;
            gap: 14px;
            padding: 0 16px 16px 16px;
            min-height: 0;
            overflow: hidden;
        }

        .panel {
            background: var(--panel-bg);
            border-radius: 24px;
            box-shadow: var(--shadow-sm);
            border: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            min-height: 0;
            opacity: 0;
            transform: translateY(12px);
            animation: panelRise 0.4s cubic-bezier(0.2, 0, 0.2, 1) forwards;
        }
        .panel-sources { animation-delay: 0ms; }
        .panel-chat { animation-delay: 80ms; }
        .panel-studio { animation-delay: 160ms; }

        .panel-header {
            padding: 18px 20px 14px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-shrink: 0;
        }

        .panel-title {
            font-family: var(--font-heading);
            font-size: 16px;
            font-weight: 700;
            color: var(--text-primary);
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .pill-badge {
            padding: 2px 9px;
            border-radius: 9999px;
            font-size: 11px;
            font-weight: 600;
            background: var(--accent-tint);
            color: var(--accent);
            border: 1px solid var(--accent-border);
        }

        .panel-content {
            flex: 1;
            overflow-y: auto;
            padding: 0 18px 18px 18px;
            display: flex;
            flex-direction: column;
            gap: 14px;
        }

        /* Light-blue hint card */
        .hint-card {
            background: var(--accent-tint);
            border: 1px solid var(--accent-border);
            border-radius: 14px;
            padding: 12px 14px;
            font-size: 12px;
            color: var(--accent-hover);
            line-height: 1.5;
            display: flex;
            align-items: flex-start;
            gap: 10px;
        }
        .hint-card svg {
            flex-shrink: 0;
            color: var(--accent);
            margin-top: 1px;
        }

        /* Sources Panel Elements */
        .two-pills-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
        }

        .add-source-box {
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }

        .input-with-button {
            display: flex;
            gap: 6px;
        }
        .input-clean {
            flex: 1;
            padding: 8px 12px;
            border-radius: 10px;
            border: 1px solid var(--border);
            font-size: 12px;
            outline: none;
            background: var(--input-bg);
            color: var(--text-primary);
            transition: border-color 0.15s ease;
        }
        .input-clean:focus {
            border-color: var(--accent);
        }

        .source-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 10px 12px;
            border-radius: 12px;
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            font-size: 12px;
            transition: all 0.15s ease;
        }
        .source-row:hover {
            background: var(--accent-tint);
            border-color: var(--accent-border);
        }
        .source-info {
            display: flex;
            align-items: center;
            gap: 8px;
            min-width: 0;
            flex: 1;
        }
        .source-title {
            font-weight: 500;
            color: var(--text-primary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .source-chunks {
            font-size: 11px;
            color: var(--text-tertiary);
            flex-shrink: 0;
        }
        .btn-remove-source {
            opacity: 0.5;
            background: none;
            border: none;
            cursor: pointer;
            color: var(--text-tertiary);
            padding: 4px;
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.15s ease;
        }
        .source-row:hover .btn-remove-source {
            opacity: 1;
        }
        .btn-remove-source:hover {
            color: #D93025;
            background: rgba(217, 48, 37, 0.1);
        }

        .empty-placeholder {
            text-align: center;
            padding: 24px 12px;
            color: var(--text-tertiary);
            font-size: 13px;
        }
        .empty-placeholder svg {
            margin: 0 auto 8px auto;
            display: block;
            color: #A0A5AA;
        }

        /* Chat Panel Elements */
        .chat-container {
            flex: 1;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            position: relative;
        }

        .chat-scroll {
            flex: 1;
            overflow-y: auto;
            padding: 20px 24px;
            display: flex;
            flex-direction: column;
            gap: 18px;
        }

        /* Empty State */
        .chat-empty-state {
            margin: auto;
            max-width: 540px;
            text-align: center;
            padding: 20px 0;
        }

        .wave-hand {
            font-size: 44px;
            display: inline-block;
            transform-origin: 70% 70%;
            animation: wave 1.8s ease-in-out 1;
            margin-bottom: 12px;
        }

        .empty-heading {
            font-family: var(--font-heading);
            font-size: 26px;
            font-weight: 700;
            color: var(--text-primary);
            margin-bottom: 8px;
        }

        .empty-sub {
            font-size: 14px;
            color: var(--text-secondary);
            margin-bottom: 26px;
            line-height: 1.5;
        }

        .suggestions-list {
            display: flex;
            flex-direction: column;
            gap: 10px;
            text-align: left;
        }

        .suggestion-card {
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 14px 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 14px;
            font-weight: 500;
            color: var(--text-primary);
            cursor: pointer;
            box-shadow: var(--shadow-sm);
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .suggestion-card:hover {
            transform: translateY(-3px);
            background: var(--accent-tint);
            border-color: var(--accent-highlight);
            box-shadow: var(--shadow-md);
        }
        .suggestion-card .card-arrow {
            color: var(--accent);
            transition: transform 0.2s ease;
        }
        .suggestion-card:hover .card-arrow {
            transform: translateX(4px);
        }

        /* Messages */
        .message-bubble {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-width: 86%;
            animation: messageSlideUp 0.3s cubic-bezier(0.2, 0, 0.2, 1) forwards;
        }

        .message-user {
            align-self: flex-end;
            background: var(--bg);
            border: 1px solid var(--border);
            border-radius: 18px 18px 4px 18px;
            padding: 12px 18px;
            color: var(--text-primary);
            font-size: 14px;
            line-height: 1.5;
        }

        .message-assistant {
            align-self: flex-start;
            background: var(--panel-bg);
            border: 1px solid var(--border-subtle);
            border-radius: 4px 18px 18px 18px;
            padding: 16px 20px;
            color: var(--text-primary);
            font-size: 14px;
            line-height: 1.6;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
            width: 100%;
        }

        .msg-summary {
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 8px;
            font-size: 15px;
        }
        .msg-section-title {
            font-family: var(--font-heading);
            font-size: 13px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--accent);
            margin: 12px 0 6px 0;
        }
        .msg-bullets {
            list-style: disc;
            padding-left: 20px;
            margin-bottom: 8px;
        }
        .msg-bullets li {
            margin-bottom: 5px;
        }
        .msg-example {
            background: var(--surface-subtle);
            border-left: 3px solid var(--accent);
            padding: 8px 12px;
            border-radius: 0 8px 8px 0;
            font-size: 13px;
            color: var(--text-secondary);
            margin-top: 8px;
        }

        /* Accuracy Score & Citation Chips */
        .citations-bar {
            display: flex;
            flex-direction: column;
            gap: 8px;
            margin-top: 12px;
            padding-top: 10px;
            border-top: 1px solid var(--border-subtle);
        }
        .accuracy-score-badge {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 9999px;
            font-size: 11px;
            font-weight: 600;
            width: fit-content;
        }
        .citation-chips-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px;
        }
        .citation-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 10px;
            border-radius: 9999px;
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            font-size: 11px;
            font-weight: 600;
            color: var(--text-secondary);
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .citation-chip:hover {
            background: var(--accent-tint);
            border-color: var(--accent);
            color: var(--accent);
            transform: translateY(-1px);
        }
        .citation-chip .chip-num {
            background: var(--accent);
            color: white;
            border-radius: 50%;
            width: 15px;
            height: 15px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 9px;
        }

        .yt-optional-link {
            font-size: 12px;
            color: var(--accent);
            text-decoration: none;
            display: inline-flex;
            align-items: center;
            gap: 4px;
            margin-top: 6px;
        }
        .yt-optional-link:hover {
            text-decoration: underline;
        }

        /* Thinking indicator */
        .thinking-dots {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 6px 12px;
            border-radius: 12px;
            background: var(--accent-tint);
            color: var(--accent);
            font-size: 12px;
            font-weight: 500;
        }
        .thinking-dots span {
            width: 5px;
            height: 5px;
            background: var(--accent);
            border-radius: 50%;
            animation: bounce 1.2s infinite ease-in-out;
        }
        .thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
        .thinking-dots span:nth-child(3) { animation-delay: 0.4s; }

        /* Soft Amber Error Box */
        .amber-box {
            background: var(--amber-bg);
            border: 1px solid var(--amber-border);
            border-radius: 14px;
            padding: 12px 16px;
            color: var(--amber-text);
            font-size: 13px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            margin: 8px 0;
        }
        .amber-box-text {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 500;
        }
        .btn-retry {
            padding: 5px 12px;
            border-radius: 8px;
            border: 1px solid #E2A03F;
            background: var(--panel-bg);
            color: var(--amber-text);
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .btn-retry:hover {
            background: #FEE75C;
        }

        /* Floating Input Bar */
        .chat-input-area {
            padding: 12px 20px 16px 20px;
            flex-shrink: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 6px;
        }

        .chat-input-pill {
            width: 100%;
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 10px 8px 16px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--panel-bg);
            box-shadow: var(--shadow-sm);
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .chat-input-pill:focus-within {
            border-color: var(--accent);
            box-shadow: 0 4px 20px rgba(11, 87, 208, 0.14);
        }

        .chat-input-pill input {
            flex: 1;
            border: none;
            outline: none;
            font-size: 14px;
            font-family: var(--font-body);
            color: var(--text-primary);
            background: transparent;
        }
        .chat-input-pill input::placeholder {
            color: var(--text-tertiary);
        }

        .btn-send-round {
            width: 36px;
            height: 36px;
            border-radius: 50%;
            border: none;
            background: var(--send-disabled-bg);
            color: var(--btn-disabled-text);
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: not-allowed;
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
            flex-shrink: 0;
        }
        .btn-send-round.active {
            background: var(--accent);
            color: white;
            cursor: pointer;
            box-shadow: 0 2px 8px rgba(11, 87, 208, 0.3);
        }
        .btn-send-round.active:hover {
            background: var(--accent-hover);
            transform: scale(1.05);
        }
        .btn-send-round.active:active {
            transform: scale(0.95);
        }

        .disclaimer-note {
            font-size: 11px;
            color: var(--text-tertiary);
            text-align: center;
        }

        /* Studio Panel Elements */
        .studio-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 8px;
        }

        .studio-tile {
            background: var(--panel-bg);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 12px 10px;
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 6px;
            text-align: center;
            cursor: pointer;
            box-shadow: var(--shadow-sm);
            transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .studio-tile:hover {
            transform: translateY(-2px);
            background: var(--accent-tint);
            border-color: var(--accent-highlight);
            box-shadow: var(--shadow-md);
        }
        .studio-tile svg {
            color: var(--accent);
            transition: transform 0.2s ease;
        }
        .studio-tile:hover svg {
            transform: scale(1.25);
        }
        .studio-tile-label {
            font-family: var(--font-heading);
            font-size: 12px;
            font-weight: 600;
            color: var(--text-primary);
        }

        /* Studio Output Card */
        .studio-output-wrap {
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 14px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .studio-output-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: var(--font-heading);
            font-size: 13px;
            font-weight: 700;
            color: var(--accent);
        }

        .dialogue-turn {
            padding: 8px 10px;
            border-radius: 10px;
            background: var(--panel-bg);
            border: 1px solid var(--border-subtle);
            color: var(--text-primary);
            font-size: 11px;
            line-height: 1.4;
        }
        .turn-alex { border-left: 3px solid #1A73E8; }
        .turn-sam { border-left: 3px solid #188038; }

        /* Notes Pinboard */
        .notes-section {
            border-top: 1px solid var(--border);
            padding-top: 14px;
            display: flex;
            flex-direction: column;
            gap: 10px;
        }
        .notes-list {
            display: flex;
            flex-direction: column;
            gap: 8px;
            max-height: 220px;
            overflow-y: auto;
        }
        .note-card {
            background: var(--note-bg);
            border: 1px solid var(--note-border);
            border-radius: 10px;
            padding: 10px 12px;
            font-size: 12px;
            color: var(--note-text);
            display: flex;
            flex-direction: column;
            gap: 4px;
            position: relative;
        }
        .note-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-weight: 600;
            color: var(--amber-text);
        }

        /* Modals */
        .modal-overlay {
            position: fixed;
            inset: 0;
            background: rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(4px);
            z-index: 100;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 20px;
            opacity: 0;
            pointer-events: none;
            transition: opacity 0.2s ease;
        }
        .modal-overlay.active {
            opacity: 1;
            pointer-events: auto;
        }
        .modal-card {
            background: var(--panel-bg);
            border-radius: 20px;
            box-shadow: var(--shadow-lg);
            width: 100%;
            max-width: 580px;
            max-height: 80vh;
            display: flex;
            flex-direction: column;
            overflow: hidden;
            transform: scale(0.95);
            transition: transform 0.2s ease;
        }
        .modal-overlay.active .modal-card {
            transform: scale(1);
        }
        .modal-header {
            padding: 18px 22px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: var(--font-heading);
            font-size: 17px;
            font-weight: 700;
        }
        .modal-body {
            padding: 20px 22px;
            overflow-y: auto;
            font-size: 14px;
            line-height: 1.6;
        }

        .highlighted-sentence,
        .user-highlight {
            background: var(--highlight-bg);
            color: var(--highlight-text);
            padding: 2px 4px;
            border-radius: 4px;
            font-weight: 500;
        }

        /* Round Uploading Spinner & Indicator */
        .spinner-round {
            width: 20px;
            height: 20px;
            border: 2.5px solid var(--accent-tint);
            border-top: 2.5px solid var(--accent);
            border-radius: 50%;
            animation: spin 0.75s linear infinite;
            flex-shrink: 0;
        }

        .spinner-round-sm {
            width: 14px;
            height: 14px;
            border: 2px solid rgba(255, 255, 255, 0.4);
            border-top: 2px solid white;
            border-radius: 50%;
            animation: spin 0.75s linear infinite;
            flex-shrink: 0;
            display: inline-block;
        }

        .spinner-round-accent {
            width: 14px;
            height: 14px;
            border: 2px solid var(--accent-tint);
            border-top: 2px solid var(--accent);
            border-radius: 50%;
            animation: spin 0.75s linear infinite;
            flex-shrink: 0;
            display: inline-block;
        }

        .source-uploading-row {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 12px 14px;
            border-radius: 14px;
            background: var(--accent-tint);
            border: 1.5px dashed var(--accent-border);
            margin-bottom: 8px;
            animation: pulseSubtle 1.8s ease-in-out infinite;
        }

        .uploading-text-wrap {
            display: flex;
            flex-direction: column;
            gap: 2px;
            min-width: 0;
            flex: 1;
        }

        .uploading-filename {
            font-size: 12px;
            font-weight: 600;
            color: var(--accent);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .uploading-subtext {
            font-size: 11px;
            color: var(--text-tertiary);
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @keyframes pulseSubtle {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.78; }
        }

        /* Feature 13: Drag & Drop Upload Overlay */
        .panel-sources {
            position: relative;
        }
        .drop-overlay {
            position: absolute;
            inset: 10px;
            border-radius: 18px;
            background: var(--accent-tint);
            border: 2px dashed var(--accent);
            z-index: 25;
            display: none;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 10px;
            color: var(--accent);
            font-family: var(--font-heading);
            font-size: 14px;
            font-weight: 700;
            pointer-events: none;
            backdrop-filter: blur(2px);
        }
        .panel-sources.drag-over .drop-overlay {
            display: flex;
        }

        /* Feature 12: Search Within Sources */
        .source-search-wrap {
            position: relative;
            display: flex;
            align-items: center;
        }
        .source-search-wrap input {
            width: 100%;
            padding: 7px 28px 7px 30px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--surface-subtle);
            color: var(--text-primary);
            font-size: 12px;
            outline: none;
            transition: border-color 0.15s ease, background 0.15s ease;
        }
        .source-search-wrap input:focus {
            border-color: var(--accent);
            background: var(--panel-bg);
        }
        .source-search-icon {
            position: absolute;
            left: 10px;
            color: var(--text-tertiary);
            pointer-events: none;
        }
        .source-search-clear {
            position: absolute;
            right: 8px;
            background: none;
            border: none;
            color: var(--text-tertiary);
            cursor: pointer;
            display: none;
            padding: 2px;
        }
        .search-matches-box {
            display: none;
            flex-direction: column;
            gap: 6px;
            max-height: 185px;
            overflow-y: auto;
            padding: 8px;
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            border-radius: 12px;
        }
        .search-match-item {
            padding: 7px 9px;
            border-radius: 8px;
            background: var(--panel-bg);
            border: 1px solid var(--border-subtle);
            font-size: 11px;
            cursor: pointer;
            transition: border-color 0.15s ease;
        }
        .search-match-item:hover {
            border-color: var(--accent);
            background: var(--accent-tint);
        }
        .search-match-item mark {
            background: var(--highlight-bg);
            color: var(--highlight-text);
            padding: 0 2px;
            border-radius: 3px;
        }

        /* Feature 3: Auto 3-Bullet Source Summary Drawer */
        .source-card-wrap {
            display: flex;
            flex-direction: column;
            gap: 4px;
        }
        .source-summary-drawer {
            margin: 0 4px 4px 4px;
            padding: 9px 11px;
            border-radius: 10px;
            background: var(--surface-subtle);
            border: 1px solid var(--accent-border);
            font-size: 11px;
            color: var(--text-secondary);
            line-height: 1.45;
        }
        .source-summary-drawer ul {
            margin: 4px 0 0 14px;
            display: flex;
            flex-direction: column;
            gap: 3px;
        }
        .btn-source-mini {
            opacity: 0.65;
            background: none;
            border: none;
            cursor: pointer;
            color: var(--accent);
            padding: 4px;
            border-radius: 6px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.15s ease;
        }
        .source-row:hover .btn-source-mini {
            opacity: 1;
        }
        .btn-source-mini:hover {
            background: var(--accent-tint);
        }

        /* Feature 1, 5, 6, 7, 14: Chat Badges, Confidence Warning, Cross-Search & Follow-ups */
        .confidence-warning-banner {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            border-radius: 10px;
            background: var(--amber-bg);
            border: 1px solid var(--amber-border);
            color: var(--amber-text);
            font-size: 12px;
            font-weight: 600;
        }
        .cross-breakdown-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px;
            font-size: 11px;
            color: var(--text-secondary);
        }
        .cross-doc-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 3px 9px;
            border-radius: 9999px;
            background: var(--accent-tint);
            border: 1px solid var(--accent-border);
            color: var(--accent);
            font-size: 11px;
            font-weight: 600;
        }
        .followups-row {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-top: 8px;
        }
        .followup-chip {
            padding: 5px 12px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--surface-subtle);
            color: var(--accent);
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            text-align: left;
            transition: all 0.15s ease;
        }
        .followup-chip:hover {
            background: var(--accent-tint);
            border-color: var(--accent);
            transform: translateY(-1px);
        }
        .chat-meta-actions {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 8px;
        }
        .btn-verify-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 11px;
            border-radius: 9999px;
            border: 1px solid var(--accent-border);
            background: var(--panel-bg);
            color: var(--accent);
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .btn-verify-pill:hover {
            background: var(--accent-tint);
        }
        .lang-select-pill {
            border: 1px solid var(--border);
            background: var(--surface-subtle);
            color: var(--text-secondary);
            border-radius: 9999px;
            padding: 3px 8px;
            font-size: 11px;
            font-weight: 600;
            outline: none;
            cursor: pointer;
        }
        .chat-controls-subbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            width: 100%;
            padding: 0 8px;
            font-size: 11px;
            color: var(--text-tertiary);
        }
        .toggle-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 2px 9px;
            border-radius: 9999px;
            border: 1px solid var(--border);
            background: var(--surface-subtle);
            color: var(--text-secondary);
            font-size: 11px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .toggle-chip.active {
            background: var(--accent-tint);
            border-color: var(--accent-border);
            color: var(--accent);
        }

        /* Feature 8: 3D Flip Flashcards */
        .flashcard-stage {
            perspective: 1000px;
            width: 100%;
            height: 175px;
            cursor: pointer;
        }
        .flashcard-inner {
            position: relative;
            width: 100%;
            height: 100%;
            transform-style: preserve-3d;
            transition: transform 0.55s cubic-bezier(0.4, 0, 0.2, 1);
        }
        .flashcard-stage.flipped .flashcard-inner {
            transform: rotateY(180deg);
        }
        .flashcard-face {
            position: absolute;
            inset: 0;
            backface-visibility: hidden;
            background: var(--panel-bg);
            border: 1px solid var(--accent-border);
            border-radius: 14px;
            padding: 14px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            overflow-y: auto;
            box-shadow: var(--shadow-sm);
        }
        .flashcard-back {
            transform: rotateY(180deg);
            background: var(--accent-tint);
            border-color: var(--accent);
        }
        .flashcard-nav {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 6px;
            margin-top: 6px;
        }

        /* Feature 7 & 2: Source Verification Split View & History Modal */
        .modal-card-wide {
            max-width: 960px;
        }
        .verify-split {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            min-height: 360px;
        }
        .verify-pane {
            background: var(--surface-subtle);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 14px;
            overflow-y: auto;
            max-height: 58vh;
        }
        .verify-passage-card {
            background: var(--panel-bg);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px;
            margin-bottom: 10px;
            font-size: 13px;
            line-height: 1.5;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        .verify-passage-card.active-passage {
            border-color: var(--accent);
            box-shadow: 0 0 0 3px var(--accent-tint);
        }
        .history-session-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding: 12px;
            border-radius: 12px;
            border: 1px solid var(--border);
            background: var(--surface-subtle);
            margin-bottom: 8px;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .history-session-row:hover,
        .history-session-row.current-session {
            background: var(--accent-tint);
            border-color: var(--accent-border);
        }
        .quiz-score-banner {
            background: var(--accent-tint);
            border: 1px solid var(--accent-border);
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 14px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
        }

        /* Keyframes */
        @keyframes panelRise {
            0% { opacity: 0; transform: translateY(12px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        @keyframes messageSlideUp {
            0% { opacity: 0; transform: translateY(10px); }
            100% { opacity: 1; transform: translateY(0); }
        }
        @keyframes wave {
            0% { transform: rotate(0deg); }
            20% { transform: rotate(14deg); }
            40% { transform: rotate(-10deg); }
            60% { transform: rotate(14deg); }
            80% { transform: rotate(-4deg); }
            100% { transform: rotate(0deg); }
        }
        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }

        /* Reduced Motion */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.001s !important;
                animation-iteration-count: 1 !important;
                transition-duration: 0.001s !important;
            }
            .panel { opacity: 1; transform: none; }
            .wave-hand { animation: none; }
        }

        /* Responsive */
        @media (max-width: 980px) {
            body { height: auto; overflow: auto; }
            .workspace-grid {
                grid-template-columns: 1fr;
                height: auto;
                overflow: visible;
            }
            .panel { height: 600px; }
            .verify-split { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>
    <!-- Top Navigation Bar -->
    <header class="topbar">
        <div class="topbar-left">
            <a href="/" class="logo">
                <div class="logo-icon">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
                        <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1-2.5-2.5Z"></path>
                        <path d="M6 6h10"></path>
                        <path d="M6 10h7"></path>
                    </svg>
                </div>
                <span class="logo-text">DocChat</span>
            </a>
            <div class="topbar-divider"></div>
            <div class="notebook-title-wrap">
                <span id="notebook-name" class="notebook-title" contenteditable="true" spellcheck="false" onblur="renameCurrentSession()">Research Notebook</span>
                <i data-lucide="edit-2" class="w-3.5 h-3.5 text-gray-400"></i>
            </div>
        </div>

        <div class="topbar-right">
            <button onclick="openHistoryModal()" class="btn-pill-subtle" title="Past Chat Sessions">
                <i data-lucide="history" class="w-3.5 h-3.5"></i>
                <span>History</span>
            </button>
            <button onclick="newNotebook()" class="btn-pill-subtle">
                <i data-lucide="plus" class="w-3.5 h-3.5"></i>
                <span>Create notebook</span>
            </button>
            <button onclick="shareNotebook()" class="btn-pill-subtle">
                <i data-lucide="share-2" class="w-3.5 h-3.5"></i>
                <span>Share</span>
            </button>
            <button id="theme-toggle-btn" onclick="toggleTheme()" class="btn-icon-round" title="Toggle Dark Mode">
                <i id="theme-icon" data-lucide="moon" class="w-4 h-4"></i>
            </button>
            <button onclick="toggleSettings()" class="btn-icon-round" title="Settings">
                <i data-lucide="settings" class="w-4 h-4"></i>
            </button>
        </div>
    </header>

    <!-- Workspace Grid -->
    <main class="workspace-grid">
        <!-- 1. SOURCES PANEL (300px Left) -->
        <section id="panel-sources" class="panel panel-sources">
            <div id="sources-drop-overlay" class="drop-overlay">
                <i data-lucide="upload-cloud" class="w-8 h-8"></i>
                <span>Drop PDF, Word, or Text files here</span>
            </div>

            <div class="panel-header">
                <div class="panel-title">
                    <span>Sources</span>
                    <span id="source-count-pill" class="pill-badge">0 sources</span>
                </div>
            </div>

            <div class="panel-content">
                <div class="hint-card">
                    <i data-lucide="info" class="w-4 h-4"></i>
                    <span>Saved sources are used to ground DocChat answers and create study materials. Drag &amp; drop files anywhere here.</span>
                </div>

                <div class="two-pills-row">
                    <button onclick="focusAddSource()" class="btn-pill-outline">
                        <i data-lucide="plus" class="w-3.5 h-3.5"></i>
                        <span>Sources</span>
                    </button>
                    <button onclick="openNoteModal()" class="btn-pill-outline">
                        <i data-lucide="edit-3" class="w-3.5 h-3.5"></i>
                        <span>Note</span>
                    </button>
                </div>

                <!-- Add Source Input Card -->
                <div class="add-source-box">
                    <div class="input-with-button">
                        <input type="text" id="url-input" class="input-clean" placeholder="Paste Web or YouTube URL...">
                        <button id="btn-add-url" onclick="addUrl()" class="btn-pill-primary" style="padding: 6px 14px; font-size: 12px;">Add</button>
                    </div>

                    <label id="upload-label" for="file-upload" class="btn-pill-outline" style="width: 100%; cursor: pointer;">
                        <i id="upload-icon" data-lucide="upload" class="w-3.5 h-3.5"></i>
                        <span id="upload-label-text">Upload PDF, Word, Text</span>
                    </label>
                    <input type="file" id="file-upload" class="hidden" multiple accept=".pdf,.docx,.txt,.doc" onchange="uploadFiles(event)" style="display: none;">
                </div>

                <!-- Search Within Sources -->
                <div class="source-search-wrap">
                    <i data-lucide="search" class="w-3.5 h-3.5 source-search-icon"></i>
                    <input type="text" id="source-search-input" placeholder="Search within sources..." oninput="onSourceSearchInput()">
                    <button id="source-search-clear" class="source-search-clear" onclick="clearSourceSearch()" title="Clear search">&times;</button>
                </div>
                <div id="source-search-results" class="search-matches-box"></div>

                <!-- Round Uploading Status Indicator -->
                <div id="sources-uploading-indicator" class="source-uploading-row" style="display: none;">
                    <div class="spinner-round"></div>
                    <div class="uploading-text-wrap">
                        <span id="uploading-filename" class="uploading-filename">Uploading document...</span>
                        <span class="uploading-subtext">Extracting text, summarizing &amp; indexing</span>
                    </div>
                </div>

                <!-- Sources List -->
                <div id="sources-list" class="flex flex-col gap-2" style="display: flex; flex-direction: column; gap: 6px;"></div>
                <div id="sources-empty" class="empty-placeholder">
                    <i data-lucide="folder-open" class="w-6 h-6"></i>
                    <p style="font-weight: 500; color: var(--text-secondary);">Saved sources will appear here</p>
                    <p style="font-size: 12px;">Upload files, drag &amp; drop, or paste links.</p>
                </div>
            </div>
        </section>

        <!-- 2. CHAT PANEL (Flexible Centre) -->
        <section class="panel panel-chat">
            <div class="chat-container">
                <div id="chat-messages" class="chat-scroll">
                    <!-- Empty State -->
                    <div id="chat-empty" class="chat-empty-state">
                        <div class="wave-hand">&#128075;</div>
                        <h2 class="empty-heading">Let's start your notebook</h2>
                        <p class="empty-sub">Ask questions in any language, verify cited passages side-by-side, or build study guides.</p>
                        <div class="suggestions-list" id="suggestions-container">
                            <div class="suggestion-card" onclick="askSuggestion('Learn about a new topic')">
                                <span>Learn about a new topic</span>
                                <i data-lucide="arrow-right" class="w-4 h-4 card-arrow"></i>
                            </div>
                            <div class="suggestion-card" onclick="askSuggestion('Summarize my sources')">
                                <span>Summarize my sources</span>
                                <i data-lucide="arrow-right" class="w-4 h-4 card-arrow"></i>
                            </div>
                            <div class="suggestion-card" onclick="askSuggestion('Make a practice quiz')">
                                <span>Make a practice quiz</span>
                                <i data-lucide="arrow-right" class="w-4 h-4 card-arrow"></i>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Floating Chat Input Bar -->
                <div class="chat-input-area">
                    <div class="chat-input-pill">
                        <i data-lucide="sparkles" class="w-4 h-4 text-blue-600" style="color: var(--accent);"></i>
                        <input type="text" id="chat-input" placeholder="Ask a question about your sources" onkeydown="handleInputKey(event)" oninput="updateSendBtn()">
                        <span id="input-source-counter" class="pill-badge">0 sources</span>
                        <button id="send-btn" class="btn-send-round" onclick="sendMessage()">
                            <i data-lucide="arrow-up" class="w-4 h-4"></i>
                        </button>
                    </div>
                    <div class="chat-controls-subbar">
                        <div style="display: flex; align-items: center; gap: 6px;">
                            <button id="cross-search-toggle" class="toggle-chip active" onclick="toggleCrossSearch()" title="Search and combine passages across all uploaded documents">
                                <i data-lucide="layers" class="w-3 h-3"></i>
                                <span>Cross-search</span>
                            </button>
                            <select id="chat-lang-select" class="lang-select-pill" title="Response Language">
                                <option value="auto">Lang: Auto</option>
                                <option value="en">English</option>
                                <option value="hi">Hindi</option>
                                <option value="gu">Gujarati</option>
                                <option value="te">Telugu</option>
                                <option value="ta">Tamil</option>
                                <option value="es">Spanish</option>
                                <option value="fr">French</option>
                                <option value="de">German</option>
                            </select>
                        </div>
                        <span class="disclaimer-note">DocChat can make mistakes, so check the cited passages.</span>
                    </div>
                </div>
            </div>
        </section>

        <!-- 3. STUDIO PANEL (300px Right) -->
        <section class="panel panel-studio">
            <div class="panel-header">
                <div class="panel-title">
                    <span>Studio</span>
                </div>
            </div>

            <div class="panel-content">
                <div class="hint-card">
                    <i data-lucide="headphones" class="w-4 h-4"></i>
                    <span>Create an Audio Overview in Hindi, Gujarati, Telugu and more</span>
                </div>

                <!-- 2-Column Grid of 8 Tiles -->
                <div class="studio-grid">
                    <div class="studio-tile" onclick="generatePodcast()">
                        <i data-lucide="play-circle" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Audio Overview</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('brief')">
                        <i data-lucide="file-text" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Brief</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('outline')">
                        <i data-lucide="list-tree" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Outline</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('faq')">
                        <i data-lucide="help-circle" class="w-5 h-5"></i>
                        <span class="studio-tile-label">FAQ</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('timeline')">
                        <i data-lucide="clock" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Timeline</span>
                    </div>
                    <div class="studio-tile" onclick="openQuizModal()">
                        <i data-lucide="award" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Quiz</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('study_guide')">
                        <i data-lucide="layers" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Flashcards</span>
                    </div>
                    <div class="studio-tile" onclick="generateArtifact('study_plan')">
                        <i data-lucide="compass" class="w-5 h-5"></i>
                        <span class="studio-tile-label">Study plan</span>
                    </div>
                </div>

                <!-- Studio Output Area -->
                <div id="studio-output" class="studio-output-wrap" style="display: none;">
                    <div class="studio-output-header">
                        <span id="studio-output-title">Studio Output</span>
                        <button onclick="closeStudioOutput()" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
                    </div>

                    <!-- Audio Player -->
                    <div id="studio-audio-player" style="display: none; flex-direction: column; gap: 10px;">
                        <div style="font-size: 11px; color: var(--accent); font-weight: 600; display: flex; align-items: center; gap: 6px;">
                            <i data-lucide="check-circle" class="w-3.5 h-3.5 text-green-600"></i>
                            <span>Audio Overview Ready &bull; Alex &amp; Sam</span>
                        </div>
                        <button id="btn-play-audio" onclick="toggleAudio()" class="btn-pill-primary" style="width: 100%; justify-content: center; gap: 8px;">
                            <i data-lucide="play" class="w-4 h-4"></i>
                            <span id="btn-play-label">Play Audio Overview</span>
                        </button>
                        <audio id="audio-element" controls style="width: 100%; height: 36px; border-radius: 8px; background: var(--surface-subtle);"></audio>
                        <a id="audio-download-link" href="#" download="podcast_overview.mp3" class="btn-pill-subtle" style="justify-content: center;">
                            <i data-lucide="download" class="w-3.5 h-3.5"></i>
                            <span>Download Podcast Audio</span>
                        </a>
                        <div style="font-size: 11px; font-weight: 700; color: var(--text-secondary); margin-top: 4px;">Dialogue Transcript</div>
                        <div id="podcast-transcript" style="max-height: 180px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; padding-top: 2px;"></div>
                    </div>

                    <!-- Interactive 3D Flashcards Deck -->
                    <div id="studio-flashcards-deck" style="display: none; flex-direction: column; gap: 8px;"></div>

                    <!-- Text/Artifact Viewer -->
                    <div id="studio-text-content" style="display: none; max-height: 220px; overflow-y: auto; font-size: 12px; line-height: 1.5; color: var(--text-primary);"></div>
                    <div id="studio-text-actions" style="display: none; gap: 6px;">
                        <button onclick="copyStudioOutput()" class="btn-pill-subtle" style="flex: 1; justify-content: center; padding: 6px 8px; font-size: 11px;">Copy</button>
                        <button onclick="saveStudioToNotes()" class="btn-pill-subtle" style="flex: 1; justify-content: center; padding: 6px 8px; font-size: 11px;">Save Note</button>
                        <button onclick="exportStudioPDF()" class="btn-pill-subtle" style="flex: 1; justify-content: center; padding: 6px 8px; font-size: 11px;" title="Download as PDF">
                            <i data-lucide="file-down" class="w-3 h-3"></i> PDF
                        </button>
                    </div>
                </div>

                <div id="studio-empty" class="empty-placeholder">
                    <i data-lucide="layout" class="w-6 h-6"></i>
                    <p style="font-weight: 500; color: var(--text-secondary);">Studio output will be saved here</p>
                    <p style="font-size: 12px;">Generate audio overviews, briefs or quizzes.</p>
                </div>

                <!-- Notes Pinboard -->
                <div class="notes-section">
                    <div style="display: flex; align-items: center; justify-content: space-between; gap: 6px;">
                        <span style="font-family: var(--font-heading); font-size: 14px; font-weight: 700;">Notes</span>
                        <div style="display: flex; gap: 4px;">
                            <button onclick="exportNotesPDF()" class="btn-pill-subtle" style="padding: 3px 8px; font-size: 11px;" title="Export all notes to PDF">PDF</button>
                            <button onclick="openNoteModal()" class="btn-pill-subtle" style="padding: 3px 10px; font-size: 11px;">+ Note</button>
                        </div>
                    </div>
                    <div id="notes-container" class="notes-list"></div>
                </div>
            </div>
        </section>
    </main>

    <!-- Citation Modal (with Highlight & Annotate) -->
    <div id="citation-modal" class="modal-overlay" onclick="closeModalOnOverlay(event, 'citation-modal')">
        <div class="modal-card">
            <div class="modal-header">
                <span id="citation-modal-title">Source Passage</span>
                <button onclick="closeModal('citation-modal')" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
            </div>
            <div class="modal-body">
                <p id="citation-modal-source" style="font-size: 12px; color: var(--accent); font-weight: 600; margin-bottom: 8px;"></p>
                <div id="citation-modal-text" style="color: var(--text-secondary); background: var(--surface-subtle); padding: 14px; border-radius: 12px; border: 1px solid var(--border); user-select: text;"></div>
                <div style="display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-top: 12px;">
                    <span style="font-size: 11px; color: var(--text-tertiary);">Tip: Select any text above to highlight &amp; save to Notes.</span>
                    <button onclick="highlightAndPinCitation()" class="btn-pill-primary" style="padding: 7px 14px; font-size: 12px;">
                        <i data-lucide="highlighter" class="w-3.5 h-3.5"></i> Highlight &amp; Pin Note
                    </button>
                </div>
            </div>
        </div>
    </div>

    <!-- Side-by-Side Source Verification Modal (#7) -->
    <div id="verify-modal" class="modal-overlay" onclick="closeModalOnOverlay(event, 'verify-modal')">
        <div class="modal-card modal-card-wide">
            <div class="modal-header">
                <span>Source Verification Mode &bull; Side-by-Side</span>
                <button onclick="closeModal('verify-modal')" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
            </div>
            <div class="modal-body">
                <div class="verify-split">
                    <div class="verify-pane">
                        <div style="font-family: var(--font-heading); font-size: 12px; font-weight: 700; color: var(--accent); margin-bottom: 8px;">AI RESPONSE (Click [1], [2] to jump)</div>
                        <div id="verify-answer-pane" style="font-size: 13px; line-height: 1.55;"></div>
                    </div>
                    <div class="verify-pane" id="verify-passages-pane">
                        <div style="font-family: var(--font-heading); font-size: 12px; font-weight: 700; color: var(--accent); margin-bottom: 8px;">CITED SOURCE PASSAGES</div>
                        <div id="verify-passages-list"></div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <!-- Chat History / Sessions Modal (#2) -->
    <div id="history-modal" class="modal-overlay" onclick="closeModalOnOverlay(event, 'history-modal')">
        <div class="modal-card">
            <div class="modal-header">
                <span>Chat History &amp; Notebooks</span>
                <div style="display: flex; align-items: center; gap: 8px;">
                    <button onclick="newNotebook(); closeModal('history-modal');" class="btn-pill-subtle" style="padding: 4px 12px; font-size: 12px;">+ New Chat</button>
                    <button onclick="closeModal('history-modal')" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
                </div>
            </div>
            <div class="modal-body" id="history-modal-body">
                <div class="empty-placeholder">Loading saved notebooks...</div>
            </div>
        </div>
    </div>

    <!-- Quiz Modal -->
    <div id="quiz-modal" class="modal-overlay" onclick="closeModalOnOverlay(event, 'quiz-modal')">
        <div class="modal-card">
            <div class="modal-header">
                <span id="quiz-modal-title">Practice Quiz</span>
                <div style="display: flex; align-items: center; gap: 8px;">
                    <span id="quiz-progress-badge" class="pill-badge" style="display: none;">0 / 0</span>
                    <button onclick="closeModal('quiz-modal')" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
                </div>
            </div>
            <div class="modal-body" id="quiz-modal-body">
                <div class="empty-placeholder">Loading practice quiz...</div>
            </div>
        </div>
    </div>

    <!-- Note Modal -->
    <div id="note-modal" class="modal-overlay" onclick="closeModalOnOverlay(event, 'note-modal')">
        <div class="modal-card" style="max-width: 440px;">
            <div class="modal-header">
                <span>New Note</span>
                <button onclick="closeModal('note-modal')" class="btn-remove-source"><i data-lucide="x" class="w-4 h-4"></i></button>
            </div>
            <div class="modal-body" style="display: flex; flex-direction: column; gap: 12px;">
                <input type="text" id="note-title-input" class="input-clean" placeholder="Note Title...">
                <textarea id="note-content-input" class="input-clean" rows="4" placeholder="Write your note or thoughts here..."></textarea>
                <button onclick="submitNewNote()" class="btn-pill-primary" style="width: 100%;">Save Note</button>
            </div>
        </div>
    </div>

    <!-- Vanilla JavaScript Application Logic -->
    <script>
        let currentSources = [];
        let currentSummaries = {};
        let expandedSummaries = new Set();
        let currentNotesCache = [];
        let chatHistory = [];
        let isGenerating = false;
        let lastFailedQuery = '';
        let activeCitations = {};
        let verifiedMessages = {};
        let verifyCounter = 0;
        let crossSearchEnabled = true;
        let currentSessionId = localStorage.getItem('docchat_session_id') || '';
        let currentCitationObj = null;
        let flashcardsDeck = [];
        let flashcardIndex = 0;
        let flashcardFlipped = false;
        let quizState = { questions: [], selected: {} };
        let searchDebounceTimer = null;

        document.addEventListener('DOMContentLoaded', () => {
            initTheme();
            initDragDropUpload();
            lucide.createIcons();
            loadSources();
            loadNotes();
            loadSuggestions();
            if (currentSessionId) {
                loadSession(currentSessionId, true);
            }
        });

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text || '';
            return div.innerHTML;
        }

        /* Feature 11: Dark Mode Toggle */
        function initTheme() {
            const saved = localStorage.getItem('docchat_theme');
            const prefersDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
            const theme = saved || (prefersDark ? 'dark' : 'light');
            applyTheme(theme);
        }

        function applyTheme(theme) {
            document.documentElement.setAttribute('data-theme', theme);
            const icon = document.getElementById('theme-icon');
            if (icon) {
                icon.setAttribute('data-lucide', theme === 'dark' ? 'sun' : 'moon');
                lucide.createIcons();
            }
        }

        function toggleTheme() {
            const cur = document.documentElement.getAttribute('data-theme') || 'light';
            const next = cur === 'dark' ? 'light' : 'dark';
            localStorage.setItem('docchat_theme', next);
            applyTheme(next);
        }

        /* Feature 13: Drag & Drop Upload onto Sources Panel */
        function initDragDropUpload() {
            const panel = document.getElementById('panel-sources');
            if (!panel) return;
            let dragCounter = 0;

            panel.addEventListener('dragenter', (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragCounter++;
                panel.classList.add('drag-over');
            });

            panel.addEventListener('dragover', (e) => {
                e.preventDefault();
                e.stopPropagation();
                panel.classList.add('drag-over');
            });

            panel.addEventListener('dragleave', (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragCounter = Math.max(0, dragCounter - 1);
                if (dragCounter === 0) panel.classList.remove('drag-over');
            });

            panel.addEventListener('drop', (e) => {
                e.preventDefault();
                e.stopPropagation();
                dragCounter = 0;
                panel.classList.remove('drag-over');
                if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                    uploadFileList(e.dataTransfer.files);
                }
            });
        }

        /* Focus URL input */
        function focusAddSource() {
            const inp = document.getElementById('url-input');
            if (inp) inp.focus();
        }

        /* Normalize sources from backend dict { name: count } or array [ name ] */
        function normalizeSources(raw) {
            if (!raw) return [];
            if (Array.isArray(raw)) {
                return raw.map(item => {
                    if (typeof item === 'object' && item !== null) {
                        return { name: item.name || String(item), chunks: item.chunks || 0 };
                    }
                    return { name: String(item), chunks: 0 };
                });
            }
            if (typeof raw === 'object') {
                return Object.entries(raw).map(([name, chunks]) => ({
                    name: String(name),
                    chunks: typeof chunks === 'number' ? chunks : (parseInt(chunks) || 0)
                }));
            }
            return [];
        }

        /* Sources Management */
        async function loadSources() {
            try {
                const res = await fetch('/api/sources');
                const data = await res.json();
                currentSources = normalizeSources(data.sources);
                currentSummaries = data.summaries || {};
                renderSources();
                updateSendBtn();
            } catch (e) {
                console.error('Failed to load sources:', e);
            }
        }

        function renderSources(filterText = '') {
            const list = document.getElementById('sources-list');
            const empty = document.getElementById('sources-empty');
            const countPill = document.getElementById('source-count-pill');
            const inputCounter = document.getElementById('input-source-counter');

            const count = currentSources.length;
            const countLabel = count + ' source' + (count === 1 ? '' : 's');
            if (countPill) countPill.textContent = countLabel;
            if (inputCounter) inputCounter.textContent = countLabel;

            const qFilter = (filterText || (document.getElementById('source-search-input')?.value || '')).trim().toLowerCase();
            const visibleSources = qFilter
                ? currentSources.filter(s => s.name.toLowerCase().includes(qFilter) || (currentSummaries[s.name] || []).join(' ').toLowerCase().includes(qFilter))
                : currentSources;

            if (count === 0) {
                if (list) list.innerHTML = '';
                if (empty) empty.style.display = 'block';
                return;
            }

            if (empty) empty.style.display = 'none';
            if (list) {
                if (visibleSources.length === 0) {
                    list.innerHTML = '<div class="empty-placeholder" style="padding: 10px;">No source names match filter.</div>';
                    return;
                }
                list.innerHTML = visibleSources.map(s => {
                    const name = s.name;
                    const chunks = s.chunks;
                    const isVideo = name.toLowerCase().includes('youtube') || name.toLowerCase().includes('video');
                    const iconName = isVideo ? 'video' : 'file-text';
                    const safeName = escapeHtml(name);
                    const encName = encodeURIComponent(name);
                    const chunkBadge = chunks > 0 ? `<span class="source-chunks">${chunks} chunks</span>` : '';
                    const bullets = currentSummaries[name] || [];
                    const isExpanded = expandedSummaries.has(name);
                    const summaryHtml = isExpanded
                        ? `<div class="source-summary-drawer">
                            <div style="font-weight:700; color:var(--accent); font-size:10px; text-transform:uppercase; letter-spacing:0.04em;">3-Bullet Summary</div>
                            ${bullets.length > 0
                                ? `<ul>${bullets.map(b => `<li>${escapeHtml(b)}</li>`).join('')}</ul>`
                                : '<div style="margin-top:4px; color:var(--text-tertiary);">Generating summary...</div>'}
                           </div>`
                        : '';
                    return `
                        <div class="source-card-wrap">
                            <div class="source-row">
                                <div class="source-info">
                                    <i data-lucide="${iconName}" class="w-3.5 h-3.5" style="color: var(--accent); flex-shrink: 0;"></i>
                                    <span class="source-title" title="${safeName}">${safeName}</span>
                                    ${chunkBadge}
                                </div>
                                <div style="display:flex; align-items:center; gap:2px;">
                                    <button class="btn-source-mini" title="${isExpanded ? 'Hide 3-bullet summary' : 'Show 3-bullet summary'}" onclick="toggleSourceSummary('${encName}')">
                                        <i data-lucide="sparkles" class="w-3.5 h-3.5"></i>
                                    </button>
                                    <button class="btn-remove-source" title="Remove source" onclick="removeSource('${encName}')">
                                        <i data-lucide="x" class="w-3.5 h-3.5"></i>
                                    </button>
                                </div>
                            </div>
                            ${summaryHtml}
                        </div>
                    `;
                }).join('');
                lucide.createIcons();
            }
        }

        /* Feature 3: Toggle / Fetch 3-Bullet Summary */
        async function toggleSourceSummary(encodedName) {
            const name = decodeURIComponent(encodedName);
            if (expandedSummaries.has(name)) {
                expandedSummaries.delete(name);
                renderSources();
                return;
            }
            expandedSummaries.add(name);
            renderSources();

            if (!currentSummaries[name] || currentSummaries[name].length === 0) {
                try {
                    const res = await fetch('/api/summarize_source', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({name})
                    });
                    const data = await res.json();
                    if (data.status === 'ok' && data.bullets) {
                        currentSummaries[name] = data.bullets;
                        renderSources();
                    }
                } catch (e) {}
            }
        }

        /* Feature 12: Search Within Sources */
        function onSourceSearchInput() {
            const input = document.getElementById('source-search-input');
            const clearBtn = document.getElementById('source-search-clear');
            const resultsBox = document.getElementById('source-search-results');
            const q = input.value.trim();

            if (clearBtn) clearBtn.style.display = q ? 'block' : 'none';
            renderSources(q);

            clearTimeout(searchDebounceTimer);
            if (q.length < 2) {
                if (resultsBox) {
                    resultsBox.style.display = 'none';
                    resultsBox.innerHTML = '';
                }
                return;
            }

            searchDebounceTimer = setTimeout(async () => {
                try {
                    const res = await fetch('/api/search_sources?q=' + encodeURIComponent(q));
                    const data = await res.json();
                    const matches = data.results || [];
                    if (!resultsBox) return;
                    if (matches.length === 0) {
                        resultsBox.style.display = 'flex';
                        resultsBox.innerHTML = '<div style="font-size:11px; color:var(--text-tertiary); padding:4px;">No matching passages found.</div>';
                        return;
                    }
                    resultsBox.style.display = 'flex';
                    const safeRegex = new RegExp('(' + q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'gi');
                    resultsBox.innerHTML = `<div style="font-size:10px; font-weight:700; color:var(--accent);">${matches.length} passage match${matches.length === 1 ? '' : 'es'}</div>` +
                        matches.map((m, idx) => {
                            const snippetHtml = escapeHtml(m.snippet).replace(safeRegex, '<mark>$1</mark>');
                            return `
                                <div class="search-match-item" onclick="openSearchMatchCitation(${idx})">
                                    <div style="font-weight:600; color:var(--accent); margin-bottom:2px;">${escapeHtml(m.source)} &bull; ${escapeHtml(m.unit)} ${escapeHtml(String(m.page))}</div>
                                    <div style="color:var(--text-secondary); line-height:1.35;">${snippetHtml}</div>
                                </div>
                            `;
                        }).join('');
                    window._lastSearchMatches = matches;
                    window._lastSearchQuery = q;
                } catch (e) {}
            }, 220);
        }

        function openSearchMatchCitation(idx) {
            const matches = window._lastSearchMatches || [];
            const m = matches[idx];
            if (!m) return;
            currentCitationObj = {
                n: idx + 1,
                source: m.source,
                unit: m.unit,
                page: m.page,
                text: m.text,
                highlight: window._lastSearchQuery || ''
            };
            document.getElementById('citation-modal-title').textContent = `Search Match`;
            document.getElementById('citation-modal-source').textContent = `Source: ${m.source} (${m.unit || 'p.'} ${m.page || 1})`;
            const q = window._lastSearchQuery || '';
            const safeRegex = q ? new RegExp('(' + q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + ')', 'gi') : null;
            let bodyHtml = escapeHtml(m.text);
            if (safeRegex) bodyHtml = bodyHtml.replace(safeRegex, '<span class="highlighted-sentence">$1</span>');
            document.getElementById('citation-modal-text').innerHTML = bodyHtml;
            openModal('citation-modal');
        }

        function clearSourceSearch() {
            const input = document.getElementById('source-search-input');
            const clearBtn = document.getElementById('source-search-clear');
            const resultsBox = document.getElementById('source-search-results');
            if (input) input.value = '';
            if (clearBtn) clearBtn.style.display = 'none';
            if (resultsBox) {
                resultsBox.style.display = 'none';
                resultsBox.innerHTML = '';
            }
            renderSources('');
        }

        async function addUrl() {
            const input = document.getElementById('url-input');
            const btn = document.getElementById('btn-add-url');
            const url = input.value.trim();
            if (!url) return;

            input.disabled = true;
            if (btn) {
                btn.disabled = true;
                btn.innerHTML = '<div class="spinner-round-sm"></div>';
            }

            const indicator = document.getElementById('sources-uploading-indicator');
            const filenameEl = document.getElementById('uploading-filename');
            if (filenameEl) {
                const isYt = url.includes('youtube.com') || url.includes('youtu.be');
                filenameEl.textContent = isYt ? 'Fetching YouTube transcript & summarizing...' : 'Fetching web page & summarizing...';
            }
            if (indicator) indicator.style.display = 'flex';

            try {
                const res = await fetch('/api/add_url', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({url})
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    input.value = '';
                    currentSources = normalizeSources(data.sources);
                    currentSummaries = data.summaries || currentSummaries;
                    if (data.new_source) expandedSummaries.add(data.new_source);
                    renderSources();
                    updateSendBtn();
                    loadSuggestions();
                } else {
                    alert('Notice: ' + (data.message || 'Could not add source URL.'));
                }
            } catch (e) {
                alert('Request failed: ' + e.message);
            } finally {
                input.disabled = false;
                if (btn) {
                    btn.disabled = false;
                    btn.textContent = 'Add';
                }
                if (indicator) indicator.style.display = 'none';
                input.focus();
            }
        }

        async function uploadFiles(e) {
            const files = e.target.files;
            await uploadFileList(files);
            e.target.value = '';
        }

        async function uploadFileList(files) {
            if (!files || files.length === 0) return;

            const fileNames = Array.from(files).map(f => f.name).join(', ');
            const indicator = document.getElementById('sources-uploading-indicator');
            const filenameEl = document.getElementById('uploading-filename');
            const uploadLabel = document.getElementById('upload-label');
            const uploadLabelText = document.getElementById('upload-label-text');

            if (filenameEl) filenameEl.textContent = 'Uploading ' + fileNames;
            if (indicator) indicator.style.display = 'flex';
            if (uploadLabel) uploadLabel.style.pointerEvents = 'none';
            if (uploadLabelText) uploadLabelText.innerHTML = '<div class="spinner-round-accent" style="vertical-align: middle; margin-right: 6px;"></div> Uploading &amp; summarizing...';

            const fd = new FormData();
            for (let f of files) {
                fd.append('file', f);
            }

            try {
                const res = await fetch('/api/upload', {
                    method: 'POST',
                    body: fd
                });
                const data = await res.json();
                if (data.status === 'ok') {
                    currentSources = normalizeSources(data.sources);
                    currentSummaries = data.summaries || currentSummaries;
                    for (const srcName of (data.new_sources || [])) {
                        expandedSummaries.add(srcName);
                    }
                    renderSources();
                    updateSendBtn();
                    loadSuggestions();
                } else {
                    alert('Upload failed: ' + (data.message || 'Error'));
                }
            } catch (err) {
                alert('Upload error: ' + err.message);
            } finally {
                if (indicator) indicator.style.display = 'none';
                if (uploadLabel) uploadLabel.style.pointerEvents = 'auto';
                if (uploadLabelText) uploadLabelText.innerHTML = 'Upload PDF, Word, Text';
                lucide.createIcons();
            }
        }

        async function removeSource(encodedName) {
            const name = decodeURIComponent(encodedName);
            try {
                await fetch('/api/remove_source', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({name})
                });
                expandedSummaries.delete(name);
                delete currentSummaries[name];
                loadSources();
                loadSuggestions();
            } catch (e) {
                console.error(e);
            }
        }

        /* Suggestions */
        async function loadSuggestions() {
            try {
                const res = await fetch('/api/suggestions');
                const data = await res.json();
                if (data.questions && data.questions.length > 0) {
                    const container = document.getElementById('suggestions-container');
                    if (container) {
                        container.innerHTML = data.questions.slice(0, 3).map(q => {
                            const safeQ = escapeHtml(q);
                            return `
                                <div class="suggestion-card" onclick="askSuggestion('${encodeURIComponent(q)}')">
                                    <span>${safeQ}</span>
                                    <i data-lucide="arrow-right" class="w-4 h-4 card-arrow"></i>
                                </div>
                            `;
                        }).join('');
                        lucide.createIcons();
                    }
                }
            } catch (e) {}
        }

        function askSuggestion(encoded) {
            const query = decodeURIComponent(encoded);
            const input = document.getElementById('chat-input');
            input.value = query;
            sendMessage();
        }

        /* Feature 1 Toggle: Multi-Doc Cross-Search */
        function toggleCrossSearch() {
            crossSearchEnabled = !crossSearchEnabled;
            const btn = document.getElementById('cross-search-toggle');
            if (btn) btn.classList.toggle('active', crossSearchEnabled);
        }

        /* Chat Logic */
        function updateSendBtn() {
            const input = document.getElementById('chat-input');
            const btn = document.getElementById('send-btn');
            const hasText = input.value.trim().length > 0;

            if (hasText && !isGenerating) {
                btn.classList.add('active');
            } else {
                btn.classList.remove('active');
            }
        }

        function handleInputKey(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        }

        function formatStructuredAnswer(rawText, clickHandlerName = 'showCitation') {
            let clean = (rawText || '').trim();
            clean = escapeHtml(clean);

            clean = clean.replace(/###\s*How it works/gi, '<div class="msg-section-title">How it works</div>');
            clean = clean.replace(/###\s*Example/gi, '<div class="msg-section-title">Example</div>');

            const lines = clean.split('\n');
            let formatted = [];
            let inBulletList = false;

            const styleInline = (str) => {
                let s = str.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
                s = s.replace(/\*(.*?)\*/g, '<em>$1</em>');
                s = s.replace(/\[(\d+)\]/g, `<span class="citation-chip" onclick="${clickHandlerName}($1)"><span class="chip-num">$1</span></span>`);
                return s;
            };

            for (let line of lines) {
                let trimmed = line.trim();
                if (trimmed.startsWith('* ') || trimmed.startsWith('- ')) {
                    if (!inBulletList) {
                        formatted.push('<ul class="msg-bullets">');
                        inBulletList = true;
                    }
                    formatted.push('<li>' + styleInline(trimmed.substring(2)) + '</li>');
                } else {
                    if (inBulletList) {
                        formatted.push('</ul>');
                        inBulletList = false;
                    }
                    if (trimmed.length > 0) {
                        let t = styleInline(trimmed);
                        if (formatted.length === 0 && !t.includes('<div class=')) {
                            formatted.push('<div class="msg-summary">' + t + '</div>');
                        } else {
                            formatted.push('<div>' + t + '</div>');
                        }
                    }
                }
            }
            if (inBulletList) formatted.push('</ul>');
            return formatted.join('');
        }

        async function sendMessage(overrideText) {
            const input = document.getElementById('chat-input');
            const query = (overrideText || input.value).trim();
            if (!query || isGenerating) return;

            const emptyEl = document.getElementById('chat-empty');
            if (emptyEl) emptyEl.style.display = 'none';

            input.value = '';
            updateSendBtn();
            isGenerating = true;

            const chatMessages = document.getElementById('chat-messages');

            const userMsg = document.createElement('div');
            userMsg.className = 'message-bubble message-user';
            userMsg.textContent = query;
            chatMessages.appendChild(userMsg);

            const assistantMsg = document.createElement('div');
            assistantMsg.className = 'message-bubble message-assistant';
            assistantMsg.innerHTML = '<div class="thinking-dots"><span></span><span></span><span></span> Thinking...</div>';
            chatMessages.appendChild(assistantMsg);
            chatMessages.scrollTop = chatMessages.scrollHeight;

            let responseBuffer = '';
            let lastMeta = null;
            const langChoice = document.getElementById('chat-lang-select')?.value || 'auto';

            try {
                const res = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        query,
                        history: chatHistory,
                        session_id: currentSessionId || null,
                        language: langChoice,
                        cross_search: crossSearchEnabled
                    })
                });

                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let streamEnded = false;
                let chunkBuffer = '';

                while (!streamEnded) {
                    const {value, done} = await reader.read();
                    if (done) break;

                    chunkBuffer += decoder.decode(value, {stream: true});
                    const lines = chunkBuffer.split('\n');
                    chunkBuffer = lines.pop();

                    for (const line of lines) {
                        const trimmed = line.trim();
                        if (!trimmed.startsWith('data: ')) continue;
                        const dataStr = trimmed.substring(6);
                        if (dataStr === '[DONE]') {
                            streamEnded = true;
                            break;
                        }

                        try {
                            const data = JSON.parse(dataStr);
                            if (data.type === 'token') {
                                responseBuffer += data.text;
                                assistantMsg.innerHTML = formatStructuredAnswer(responseBuffer);
                                chatMessages.scrollTop = chatMessages.scrollHeight;
                            } else if (data.type === 'meta') {
                                lastMeta = data;
                                if (data.session_id) {
                                    currentSessionId = data.session_id;
                                    localStorage.setItem('docchat_session_id', currentSessionId);
                                }
                                for (let c of (data.citations || [])) {
                                    activeCitations[c.n] = c;
                                }
                                renderCitationsBar(assistantMsg, data, query, responseBuffer);
                                chatMessages.scrollTop = chatMessages.scrollHeight;
                            } else if (data.type === 'error_amber') {
                                lastFailedQuery = data.query || query;
                                assistantMsg.innerHTML = `
                                    <div class="amber-box">
                                        <div class="amber-box-text">
                                            <i data-lucide="alert-triangle" class="w-4 h-4 text-amber-700"></i>
                                            <span>${escapeHtml(data.message)}</span>
                                        </div>
                                        <button class="btn-retry" onclick="retryLastQuestion()">Try again</button>
                                    </div>
                                `;
                                lucide.createIcons();
                            }
                        } catch (err) {}
                    }
                }

                if (responseBuffer) {
                    chatHistory.push({role: 'user', content: query});
                    chatHistory.push({role: 'assistant', content: responseBuffer});
                    // Feature 6: Follow-up Question Chips after valid answer
                    if (!assistantMsg.querySelector('.amber-box')) {
                        loadFollowupsForMessage(assistantMsg, query, responseBuffer);
                    }
                }
            } catch (err) {
                lastFailedQuery = query;
                assistantMsg.innerHTML = `
                    <div class="amber-box">
                        <div class="amber-box-text">
                            <i data-lucide="alert-triangle" class="w-4 h-4 text-amber-700"></i>
                            <span>Gemini took too long to reply. Your question is saved.</span>
                        </div>
                        <button class="btn-retry" onclick="retryLastQuestion()">Try again</button>
                    </div>
                `;
                lucide.createIcons();
            } finally {
                isGenerating = false;
                updateSendBtn();
                input.focus();
            }
        }

        function renderCitationsBar(msgEl, meta, queryText = '', answerText = '') {
            let existing = msgEl.querySelector('.citations-bar');
            if (existing) existing.remove();

            const citations = meta.citations || [];
            const accuracy = meta.accuracy;
            const breakdown = meta.source_breakdown || [];
            const langInfo = meta.language;
            const ytUrl = meta.yt_url;
            const concept = meta.concept || queryText;

            const msgId = 'v_' + (++verifyCounter);
            verifiedMessages[msgId] = {
                query: queryText,
                answer: answerText || msgEl.innerText,
                citations: citations
            };

            const bar = document.createElement('div');
            bar.className = 'citations-bar';

            // Feature 5: Confidence Threshold Warning Banner (< 75%)
            if (accuracy && (accuracy.low_confidence || accuracy.score < 75)) {
                const warn = document.createElement('div');
                warn.className = 'confidence-warning-banner';
                warn.innerHTML = `
                    <i data-lucide="alert-triangle" class="w-4 h-4" style="flex-shrink:0;"></i>
                    <span>Low confidence (${accuracy.score}%) &mdash; answer may be incomplete or inaccurate relative to your sources.</span>
                `;
                bar.appendChild(warn);
            }

            // 1. Accuracy Badge + Multi-language badge + Actions row
            const topRow = document.createElement('div');
            topRow.className = 'chat-meta-actions';

            if (accuracy && accuracy.score) {
                const accBadge = document.createElement('div');
                accBadge.className = 'accuracy-score-badge';
                accBadge.style.cssText = `background: ${accuracy.bg}; color: ${accuracy.color}; border: 1px solid ${accuracy.color}35;`;
                accBadge.innerHTML = `
                    <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="20 6 9 17 4 12"></polyline></svg>
                    <span>Factual Accuracy: <strong>${accuracy.score}%</strong> &bull; ${escapeHtml(accuracy.level)}</span>
                `;
                topRow.appendChild(accBadge);
            }

            if (langInfo && langInfo.name && langInfo.code !== 'en') {
                const langBadge = document.createElement('span');
                langBadge.className = 'pill-badge';
                langBadge.textContent = `Lang: ${langInfo.name}`;
                topRow.appendChild(langBadge);
            }

            if (citations.length > 0) {
                const verifyBtn = document.createElement('button');
                verifyBtn.className = 'btn-verify-pill';
                verifyBtn.onclick = () => openVerifyModal(msgId);
                verifyBtn.innerHTML = `<i data-lucide="columns" class="w-3 h-3"></i><span>Verify Side-by-Side</span>`;
                topRow.appendChild(verifyBtn);
            }

            if (answerText) {
                const pinBtn = document.createElement('button');
                pinBtn.className = 'btn-verify-pill';
                pinBtn.onclick = () => pinChatAnswerToNotes(queryText, answerText, citations);
                pinBtn.innerHTML = `<i data-lucide="bookmark-plus" class="w-3 h-3"></i><span>Pin Note</span>`;
                topRow.appendChild(pinBtn);
            }

            bar.appendChild(topRow);

            // Feature 1: Multi-Document Cross-Search Breakdown
            if (breakdown.length >= 2) {
                const bdRow = document.createElement('div');
                bdRow.className = 'cross-breakdown-row';
                bdRow.innerHTML = `<span style="font-weight:600;">Cross-search sources:</span>` +
                    breakdown.map(b => `<span class="cross-doc-pill">${escapeHtml(b.source)} &bull; ${b.passages} hit${b.passages === 1 ? '' : 's'} (${b.share_pct}%)</span>`).join('');
                bar.appendChild(bdRow);
            }

            // 2. Clickable Citation Chips Row
            if (citations.length > 0) {
                const chipsRow = document.createElement('div');
                chipsRow.className = 'citation-chips-row';
                for (let c of citations) {
                    const chip = document.createElement('span');
                    chip.className = 'citation-chip';
                    chip.onclick = () => showCitation(c.n);
                    chip.innerHTML = `<span class="chip-num">${c.n}</span> <span>${escapeHtml(c.source)}</span>`;
                    chipsRow.appendChild(chip);
                }
                bar.appendChild(chipsRow);
            }

            // 3. Optional YouTube Tutorial Link
            if (ytUrl && concept) {
                const ytLink = document.createElement('a');
                ytLink.className = 'yt-optional-link';
                ytLink.href = ytUrl;
                ytLink.target = '_blank';
                ytLink.innerHTML = `<i data-lucide="video" class="w-3 h-3"></i> Tutorials on "${escapeHtml(concept)}" &nearr;`;
                bar.appendChild(ytLink);
            }

            msgEl.appendChild(bar);
            lucide.createIcons();
        }

        /* Feature 6: Follow-up Question Suggestions */
        async function loadFollowupsForMessage(msgEl, query, answer) {
            try {
                const res = await fetch('/api/followups', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({query, answer})
                });
                const data = await res.json();
                const followups = (data.followups || []).slice(0, 3);
                if (followups.length === 0) return;

                let existing = msgEl.querySelector('.followups-row');
                if (existing) existing.remove();

                const row = document.createElement('div');
                row.className = 'followups-row';
                for (const q of followups) {
                    const btn = document.createElement('button');
                    btn.className = 'followup-chip';
                    btn.textContent = q;
                    btn.onclick = () => {
                        const input = document.getElementById('chat-input');
                        if (input) input.value = q;
                        sendMessage(q);
                    };
                    row.appendChild(btn);
                }
                msgEl.appendChild(row);
                const chatMessages = document.getElementById('chat-messages');
                if (chatMessages) chatMessages.scrollTop = chatMessages.scrollHeight;
            } catch (e) {}
        }

        /* Feature 4 & Citations: Highlight Supporting Sentence + User Highlight Annotation */
        function renderHighlightedPassageHtml(text, targetSentence) {
            const raw = text || 'No passage text available.';
            if (targetSentence && raw.includes(targetSentence)) {
                const idx = raw.indexOf(targetSentence);
                const before = escapeHtml(raw.slice(0, idx));
                const mid = `<span class="highlighted-sentence">${escapeHtml(targetSentence)}</span>`;
                const after = escapeHtml(raw.slice(idx + targetSentence.length));
                return before + mid + after;
            }
            const sentences = raw.match(/[^.!?]+[.!?]+/g) || [raw];
            return sentences.map((s, idx) =>
                idx === 0 ? `<span class="highlighted-sentence">${escapeHtml(s)}</span>` : escapeHtml(s)
            ).join(' ');
        }

        function showCitation(num) {
            const c = activeCitations[num];
            if (!c) return;
            currentCitationObj = c;

            document.getElementById('citation-modal-title').textContent = `Passage [${c.n}]`;
            document.getElementById('citation-modal-source').textContent = `Source: ${c.source} (${c.unit || 'p.'} ${c.page || '1'})`;
            document.getElementById('citation-modal-text').innerHTML = renderHighlightedPassageHtml(c.text, c.highlight);
            openModal('citation-modal');
            lucide.createIcons();
        }

        async function highlightAndPinCitation() {
            if (!currentCitationObj) return;
            const container = document.getElementById('citation-modal-text');
            let selected = (window.getSelection ? window.getSelection().toString() : '').trim();
            if (!selected) {
                selected = (currentCitationObj.highlight || currentCitationObj.text || '').slice(0, 260).trim();
            }
            if (!selected) return;

            // Visually apply yellow highlight inside the open passage box
            const currentHtml = container.innerHTML;
            const safeSel = escapeHtml(selected);
            if (!currentHtml.includes(`<mark class="user-highlight">${safeSel}</mark>`)) {
                container.innerHTML = currentHtml.replace(safeSel, `<mark class="user-highlight">${safeSel}</mark>`);
            }

            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        title: `Highlight: ${currentCitationObj.source} (${currentCitationObj.unit || 'p.'} ${currentCitationObj.page || 1})`,
                        content: selected,
                        category: 'highlight',
                        sources: [currentCitationObj.source]
                    })
                });
                loadNotes();
                alert('Highlighted snippet pinned to your Studio Notes!');
            } catch (e) {
                alert('Failed to save highlight.');
            }
        }

        async function pinChatAnswerToNotes(queryText, answerText, citations) {
            const title = 'Pinned: ' + (queryText || 'Chat Insight').slice(0, 50);
            const sources = Array.from(new Set((citations || []).map(c => c.source)));
            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        title,
                        content: answerText,
                        category: 'pinned_answer',
                        sources
                    })
                });
                loadNotes();
                alert('Answer pinned to Studio Notes!');
            } catch (e) {
                alert('Could not pin note.');
            }
        }

        /* Feature 7: Side-by-Side Source Verification Mode */
        function openVerifyModal(msgId) {
            const entry = verifiedMessages[msgId];
            if (!entry) return;
            window._activeVerifyCitations = entry.citations || [];

            const answerPane = document.getElementById('verify-answer-pane');
            const passagesList = document.getElementById('verify-passages-list');

            answerPane.innerHTML = formatStructuredAnswer(entry.answer, 'jumpToVerifyPassage');
            passagesList.innerHTML = (entry.citations || []).map(c => `
                <div id="verify-passage-${c.n}" class="verify-passage-card">
                    <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
                        <span style="font-weight:700; color:var(--accent); font-size:12px;">[${c.n}] ${escapeHtml(c.source)} &bull; ${escapeHtml(c.unit || 'p.')} ${escapeHtml(String(c.page || 1))}</span>
                        <button onclick="pinVerifyPassage(${c.n})" class="btn-verify-pill" style="padding:2px 8px; font-size:10px;">Highlight &amp; Pin</button>
                    </div>
                    <div style="color:var(--text-secondary);">${renderHighlightedPassageHtml(c.text, c.highlight)}</div>
                </div>
            `).join('');

            openModal('verify-modal');
            lucide.createIcons();
        }

        function jumpToVerifyPassage(num) {
            const target = document.getElementById('verify-passage-' + num);
            if (!target) return;
            document.querySelectorAll('.verify-passage-card').forEach(el => el.classList.remove('active-passage'));
            target.classList.add('active-passage');
            target.scrollIntoView({behavior: 'smooth', block: 'nearest'});
        }

        async function pinVerifyPassage(num) {
            const c = (window._activeVerifyCitations || []).find(item => item.n === num) || activeCitations[num];
            if (!c) return;
            const snippet = (c.highlight || c.text || '').slice(0, 260).trim();
            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        title: `Verified [${c.n}]: ${c.source}`,
                        content: snippet,
                        category: 'highlight',
                        sources: [c.source]
                    })
                });
                loadNotes();
                alert('Verified passage highlighted & saved to Notes!');
            } catch (e) {}
        }

        function retryLastQuestion() {
            if (lastFailedQuery) {
                sendMessage(lastFailedQuery);
            }
        }

        /* Studio Functions */
        async function generatePodcast() {
            if (currentSources.length === 0) {
                alert('Please upload a source document or link first before generating Audio Overview.');
                return;
            }

            showStudioOutput('Audio Overview (Alex & Sam)', 'Synthesizing podcast audio and two-host dialogue...');
            document.getElementById('studio-audio-player').style.display = 'none';
            document.getElementById('studio-flashcards-deck').style.display = 'none';

            try {
                const res = await fetch('/api/podcast', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({format: 'deep_dive', length: 'default'})
                });

                const data = await res.json();
                if (data.status !== 'ok') {
                    showStudioOutput('Audio Overview', escapeHtml(data.message || 'Generation failed.'));
                    return;
                }

                document.getElementById('studio-empty').style.display = 'none';
                document.getElementById('studio-output').style.display = 'flex';
                document.getElementById('studio-output-title').textContent = 'Audio Overview (Alex & Sam)';

                document.getElementById('studio-text-content').style.display = 'none';
                document.getElementById('studio-text-actions').style.display = 'none';
                document.getElementById('studio-flashcards-deck').style.display = 'none';

                const playerWrap = document.getElementById('studio-audio-player');
                playerWrap.style.display = 'flex';

                const audio = document.getElementById('audio-element');
                audio.src = data.audio_url;
                audio.load();

                audio.onplay = () => updateAudioPlayButton(true);
                audio.onpause = () => updateAudioPlayButton(false);
                audio.onended = () => updateAudioPlayButton(false);

                audio.play().then(() => {
                    updateAudioPlayButton(true);
                }).catch(() => {
                    updateAudioPlayButton(false);
                });

                const dlLink = document.getElementById('audio-download-link');
                dlLink.href = data.audio_url;
                dlLink.download = (data.content_type && data.content_type.includes('wav')) ? 'podcast_overview.wav' : 'podcast_overview.mp3';

                const transcriptDiv = document.getElementById('podcast-transcript');
                if (data.script && data.script.length > 0) {
                    transcriptDiv.innerHTML = data.script.map(s => {
                        const isAlex = s.speaker.toLowerCase() === 'alex';
                        return `
                            <div class="dialogue-turn ${isAlex ? 'turn-alex' : 'turn-sam'}">
                                <strong>${escapeHtml(s.speaker)}:</strong> ${escapeHtml(s.text)}
                            </div>
                        `;
                    }).join('');
                }
                lucide.createIcons();
            } catch (err) {
                showStudioOutput('Audio Overview Notice', 'Podcast synthesis could not complete: ' + err.message);
            }
        }

        async function generateArtifact(type) {
            if (currentSources.length === 0) {
                alert('Please upload a source first before generating studio materials.');
                return;
            }

            const typeNames = {
                brief: 'Briefing Doc',
                outline: 'Topic Outline',
                faq: 'FAQ Sheet',
                timeline: 'Timeline Review',
                study_guide: 'Flashcards Deck',
                study_plan: 'Structured Study Plan'
            };
            const title = typeNames[type] || 'Studio Document';
            showStudioOutput(title, 'Analyzing sources and generating ' + title + '...');

            try {
                const res = await fetch('/api/artifact', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({type})
                });
                const data = await res.json();

                document.getElementById('studio-empty').style.display = 'none';
                document.getElementById('studio-output').style.display = 'flex';
                document.getElementById('studio-audio-player').style.display = 'none';
                document.getElementById('studio-output-title').textContent = data.title || title;

                const deckEl = document.getElementById('studio-flashcards-deck');
                const textDiv = document.getElementById('studio-text-content');

                // Feature 8: Interactive 3D Flashcards Deck
                let parsedCards = data.cards || [];
                if (parsedCards.length === 0 && (type === 'study_guide' || type === 'flashcards') && data.text) {
                    parsedCards = parseFlashcardsFallback(data.text);
                }

                window._lastStudioRawText = data.text || '';

                if (parsedCards.length > 0) {
                    flashcardsDeck = parsedCards;
                    flashcardIndex = 0;
                    flashcardFlipped = false;
                    textDiv.style.display = 'none';
                    deckEl.style.display = 'flex';
                    renderFlashcard();
                } else {
                    deckEl.style.display = 'none';
                    textDiv.style.display = 'block';
                    textDiv.innerHTML = formatMarkdown(data.text);
                }

                document.getElementById('studio-text-actions').style.display = 'flex';
                lucide.createIcons();
            } catch (e) {
                showStudioOutput(title, 'Error generating artifact: ' + e.message);
            }
        }

        function parseFlashcardsFallback(text) {
            const cards = [];
            const qaBlocks = text.split(/\n(?=(?:\*\*Q:|Q:|\d+[.)]))/i);
            for (const blk of qaBlocks) {
                const qMatch = blk.match(/(?:\*\*Q:\*\*|Q:|\d+[.)])\s*(.+)/i);
                const aMatch = blk.match(/(?:\*\*A:\*\*|A:)\s*([\s\S]+)/i);
                if (qMatch && aMatch) {
                    cards.push({front: qMatch[1].trim(), back: aMatch[1].trim(), difficulty: 'medium', source: ''});
                }
            }
            return cards;
        }

        function renderFlashcard() {
            const deckEl = document.getElementById('studio-flashcards-deck');
            if (!deckEl || flashcardsDeck.length === 0) return;
            const card = flashcardsDeck[flashcardIndex];
            const total = flashcardsDeck.length;

            deckEl.innerHTML = `
                <div class="flashcard-stage ${flashcardFlipped ? 'flipped' : ''}" onclick="flipCurrentCard()" title="Click to flip card">
                    <div class="flashcard-inner">
                        <div class="flashcard-face">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span class="pill-badge">QUESTION</span>
                                <span style="font-size:10px; color:var(--text-tertiary);">${escapeHtml(card.difficulty || 'medium')}</span>
                            </div>
                            <div style="font-size:13px; font-weight:600; color:var(--text-primary); line-height:1.45; margin:8px 0;">${escapeHtml(card.front)}</div>
                            <div style="font-size:10px; color:var(--accent); text-align:right;">Click card to reveal answer &rarr;</div>
                        </div>
                        <div class="flashcard-face flashcard-back">
                            <div style="display:flex; justify-content:space-between; align-items:center;">
                                <span class="pill-badge">ANSWER</span>
                                ${card.source ? `<span style="font-size:10px; color:var(--text-secondary);">${escapeHtml(card.source)}</span>` : ''}
                            </div>
                            <div style="font-size:12px; color:var(--text-primary); line-height:1.5; margin:8px 0;">${escapeHtml(card.back)}</div>
                            <div style="font-size:10px; color:var(--accent); text-align:right;">&larr; Click to see question</div>
                        </div>
                    </div>
                </div>
                <div class="flashcard-nav">
                    <button onclick="prevFlashcard()" class="btn-pill-subtle" style="padding:4px 10px; font-size:11px;">&larr; Prev</button>
                    <span style="font-size:11px; font-weight:700; color:var(--text-secondary);">${flashcardIndex + 1} / ${total}</span>
                    <button onclick="nextFlashcard()" class="btn-pill-subtle" style="padding:4px 10px; font-size:11px;">Next &rarr;</button>
                    <button onclick="shuffleFlashcards()" class="btn-pill-subtle" style="padding:4px 8px; font-size:11px;" title="Shuffle cards">Mix</button>
                </div>
            `;
        }

        function flipCurrentCard() {
            flashcardFlipped = !flashcardFlipped;
            const stage = document.querySelector('#studio-flashcards-deck .flashcard-stage');
            if (stage) stage.classList.toggle('flipped', flashcardFlipped);
        }

        function prevFlashcard() {
            if (flashcardsDeck.length === 0) return;
            flashcardIndex = (flashcardIndex - 1 + flashcardsDeck.length) % flashcardsDeck.length;
            flashcardFlipped = false;
            renderFlashcard();
        }

        function nextFlashcard() {
            if (flashcardsDeck.length === 0) return;
            flashcardIndex = (flashcardIndex + 1) % flashcardsDeck.length;
            flashcardFlipped = false;
            renderFlashcard();
        }

        function shuffleFlashcards() {
            for (let i = flashcardsDeck.length - 1; i > 0; i--) {
                const j = Math.floor(Math.random() * (i + 1));
                [flashcardsDeck[i], flashcardsDeck[j]] = [flashcardsDeck[j], flashcardsDeck[i]];
            }
            flashcardIndex = 0;
            flashcardFlipped = false;
            renderFlashcard();
        }

        function formatMarkdown(text) {
            if (!text) return '';
            let html = escapeHtml(text);
            html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            html = html.replace(/^###\s+(.*$)/gim, '<div style="font-weight:700; color:var(--accent); margin-top:8px;">$1</div>');
            html = html.replace(/^##\s+(.*$)/gim, '<div style="font-weight:700; font-size:13px; margin-top:10px;">$1</div>');
            html = html.replace(/^\*\s+(.*$)/gim, '<li style="margin-left:14px;">$1</li>');
            html = html.replace(/\n/g, '<br>');
            return html;
        }

        function showStudioOutput(title, statusMsg) {
            document.getElementById('studio-empty').style.display = 'none';
            const wrap = document.getElementById('studio-output');
            wrap.style.display = 'flex';
            document.getElementById('studio-output-title').textContent = title;

            const deckEl = document.getElementById('studio-flashcards-deck');
            if (deckEl) deckEl.style.display = 'none';

            const textDiv = document.getElementById('studio-text-content');
            textDiv.style.display = 'block';
            textDiv.innerHTML = `<span style="color: var(--text-tertiary);">${escapeHtml(statusMsg)}</span>`;

            document.getElementById('studio-audio-player').style.display = 'none';
            document.getElementById('studio-text-actions').style.display = 'none';
        }

        function closeStudioOutput() {
            document.getElementById('studio-output').style.display = 'none';
            document.getElementById('studio-empty').style.display = 'block';
        }

        function toggleAudio() {
            const audio = document.getElementById('audio-element');
            if (!audio || !audio.src) return;
            if (audio.paused) {
                audio.play();
            } else {
                audio.pause();
            }
        }

        function updateAudioPlayButton(isPlaying) {
            const btn = document.getElementById('btn-play-audio');
            const label = document.getElementById('btn-play-label');
            if (!btn || !label) return;
            if (isPlaying) {
                btn.innerHTML = '<i data-lucide="pause" class="w-4 h-4"></i> <span>Pause Audio</span>';
            } else {
                btn.innerHTML = '<i data-lucide="play" class="w-4 h-4"></i> <span>Play Audio Overview</span>';
            }
            lucide.createIcons();
        }

        function copyStudioOutput() {
            const textDiv = document.getElementById('studio-text-content');
            const content = window._lastStudioRawText || (textDiv ? textDiv.innerText : '');
            if (content) {
                navigator.clipboard.writeText(content);
                alert('Copied to clipboard!');
            }
        }

        async function saveStudioToNotes() {
            const title = document.getElementById('studio-output-title').textContent;
            const textDiv = document.getElementById('studio-text-content');
            const content = window._lastStudioRawText || (textDiv ? textDiv.innerText : '');
            if (!content) return;

            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({title, content, category: 'summary'})
                });
                loadNotes();
                alert('Saved to your Notes pinboard!');
            } catch (e) {
                alert('Failed to save note.');
            }
        }

        /* Feature 10: Export to PDF */
        async function downloadPdf(title, content) {
            if (!content || !content.trim()) {
                alert('Nothing available to export yet.');
                return;
            }
            try {
                const res = await fetch('/api/export_pdf', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({title, content})
                });
                if (!res.ok) {
                    const err = await res.json().catch(() => ({}));
                    alert('PDF export failed: ' + (err.message || res.statusText));
                    return;
                }
                const blob = await res.blob();
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = (title.replace(/[^a-zA-Z0-9_-]+/g, '_') || 'docchat_export') + '.pdf';
                document.body.appendChild(a);
                a.click();
                a.remove();
                URL.revokeObjectURL(url);
            } catch (e) {
                alert('PDF export error: ' + e.message);
            }
        }

        function exportStudioPDF() {
            const title = document.getElementById('studio-output-title').textContent || 'DocChat Studio Export';
            const textDiv = document.getElementById('studio-text-content');
            const content = window._lastStudioRawText || (textDiv ? textDiv.innerText : '');
            downloadPdf(title, content);
        }

        function exportNotesPDF() {
            if (!currentNotesCache || currentNotesCache.length === 0) {
                alert('Save a note or highlight first before exporting PDF.');
                return;
            }
            const md = currentNotesCache.map(n => `## ${n.title}\n_Saved: ${n.created_at}_\n\n${n.content}\n\n---`).join('\n\n');
            downloadPdf('DocChat_Research_Notes', md);
        }

        /* Feature 9: Interactive Quiz Modal with Live Score & X/N Results Screen */
        async function openQuizModal(count = 5) {
            if (currentSources.length === 0) {
                alert('Please upload a source first before generating practice quizzes.');
                return;
            }

            openModal('quiz-modal');
            const body = document.getElementById('quiz-modal-body');
            const prog = document.getElementById('quiz-progress-badge');
            if (prog) prog.style.display = 'none';
            body.innerHTML = `<div class="empty-placeholder">Analyzing sources and generating ${count} practice questions...</div>`;

            try {
                const res = await fetch('/api/quiz?count=' + count);
                const data = await res.json();
                const quiz = data.quiz || [];
                if (quiz.length === 0) {
                    body.innerHTML = '<div class="empty-placeholder">No quiz questions generated.</div>';
                    return;
                }

                quizState = { questions: quiz, selected: {} };
                renderQuizBody();
            } catch (err) {
                body.innerHTML = '<div class="empty-placeholder">Failed to generate quiz: ' + err.message + '</div>';
            }
        }

        function renderQuizBody() {
            const body = document.getElementById('quiz-modal-body');
            const prog = document.getElementById('quiz-progress-badge');
            const quiz = quizState.questions;
            const answeredCount = Object.keys(quizState.selected).length;
            const correctCount = quiz.reduce((acc, q, i) => acc + (quizState.selected[i] === q.correct ? 1 : 0), 0);

            if (prog) {
                prog.style.display = 'inline-block';
                prog.textContent = `${answeredCount} / ${quiz.length} answered`;
            }

            let scoreBannerHtml = '';
            if (answeredCount === quiz.length && quiz.length > 0) {
                const pct = Math.round((correctCount / quiz.length) * 100);
                const tier = pct >= 80 ? 'Mastery!' : (pct >= 60 ? 'Good Progress' : 'Review Recommended');
                scoreBannerHtml = `
                    <div class="quiz-score-banner">
                        <div>
                            <div style="font-family:var(--font-heading); font-size:18px; font-weight:700; color:var(--accent);">Score: ${correctCount} / ${quiz.length} correct (${pct}%)</div>
                            <div style="font-size:12px; color:var(--text-secondary); margin-top:2px;">Performance: <strong>${tier}</strong></div>
                        </div>
                        <div style="display:flex; gap:6px;">
                            <button onclick="retakeQuiz()" class="btn-pill-subtle" style="padding:6px 12px; font-size:12px;">Retake</button>
                            <button onclick="openQuizModal(${quiz.length === 5 ? 10 : 5})" class="btn-pill-primary" style="padding:6px 12px; font-size:12px;">Try ${quiz.length === 5 ? 10 : 5} Qs</button>
                        </div>
                    </div>
                `;
            }

            body.innerHTML = scoreBannerHtml + quiz.map((q, idx) => {
                const chosen = quizState.selected[idx];
                const isAnswered = chosen !== undefined;
                const isCorrect = isAnswered && chosen === q.correct;
                const feedbackStyle = isCorrect
                    ? 'background:#E6F4EA; color:#137333;'
                    : 'background:#FCE8E6; color:#C5221F;';
                const feedbackText = isCorrect
                    ? `<strong>&#10004; Correct!</strong> ${escapeHtml(q.explanation || '')}`
                    : `<strong>&#10006; Incorrect!</strong> Correct option: ${q.correct + 1}. ${escapeHtml(q.explanation || '')}`;

                return `
                    <div style="background: var(--surface-subtle); border: 1px solid var(--border); border-radius: 14px; padding: 14px; margin-bottom: 12px;">
                        <p style="font-weight: 600; font-size: 14px; margin-bottom: 8px; color: var(--text-primary);">${idx + 1}. ${escapeHtml(q.question)}</p>
                        <div style="display: flex; flex-direction: column; gap: 6px;">
                            ${q.options.map((opt, oIdx) => `
                                <label style="display: flex; align-items: center; gap: 8px; font-size: 13px; cursor: pointer; padding: 6px 10px; border-radius: 8px; transition: background 0.15s;" onmouseover="this.style.background='var(--accent-tint)'" onmouseout="this.style.background='transparent'">
                                    <input type="radio" name="q_${idx}" value="${oIdx}" ${chosen === oIdx ? 'checked' : ''} ${isAnswered ? 'disabled' : ''} onchange="selectQuizAnswer(${idx}, ${oIdx})">
                                    <span>${escapeHtml(opt)}</span>
                                </label>
                            `).join('')}
                        </div>
                        ${isAnswered ? `<div style="margin-top:8px; font-size:12px; padding:8px; border-radius:8px; ${feedbackStyle}">${feedbackText}</div>` : ''}
                    </div>
                `;
            }).join('');
        }

        function selectQuizAnswer(qIdx, selectedOpt) {
            quizState.selected[qIdx] = selectedOpt;
            renderQuizBody();
        }

        function retakeQuiz() {
            quizState.selected = {};
            renderQuizBody();
        }

        /* Notes Management */
        async function loadNotes() {
            try {
                const res = await fetch('/api/notes');
                const data = await res.json();
                currentNotesCache = data.notes || [];
                renderNotes(currentNotesCache);
            } catch (e) {}
        }

        function renderNotes(notes) {
            const container = document.getElementById('notes-container');
            if (!container) return;
            if (notes.length === 0) {
                container.innerHTML = '<span style="font-size: 11px; color: var(--text-tertiary); text-align: center; display: block; padding: 8px 0;">No notes saved yet.</span>';
                return;
            }

            container.innerHTML = notes.map(n => `
                <div class="note-card">
                    <div class="note-header">
                        <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(n.title)}</span>
                        <button onclick="deleteNote('${escapeHtml(n.id)}')" class="btn-remove-source" style="opacity:0.75; padding:2px;" title="Delete note">
                            <i data-lucide="x" class="w-3 h-3"></i>
                        </button>
                    </div>
                    <p style="font-size: 11px; line-height: 1.4; color: var(--note-text);">${escapeHtml(n.content).substring(0, 140)}${n.content.length > 140 ? '...' : ''}</p>
                </div>
            `).join('');
            lucide.createIcons();
        }

        async function deleteNote(noteId) {
            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({action: 'delete', id: noteId})
                });
                loadNotes();
            } catch (e) {}
        }

        function openNoteModal() {
            document.getElementById('note-title-input').value = '';
            document.getElementById('note-content-input').value = '';
            openModal('note-modal');
        }

        async function submitNewNote() {
            const title = document.getElementById('note-title-input').value.trim() || 'Quick Note';
            const content = document.getElementById('note-content-input').value.trim();
            if (!content) return;

            try {
                await fetch('/api/notes', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({title, content})
                });
                closeModal('note-modal');
                loadNotes();
            } catch (e) {
                alert('Error saving note.');
            }
        }

        /* Feature 2: Chat History / Sessions Management */
        async function openHistoryModal() {
            openModal('history-modal');
            const body = document.getElementById('history-modal-body');
            body.innerHTML = '<div class="empty-placeholder">Loading past notebooks...</div>';
            try {
                const res = await fetch('/api/sessions');
                const data = await res.json();
                const sessions = data.sessions || [];
                if (sessions.length === 0) {
                    body.innerHTML = '<div class="empty-placeholder">No saved conversations yet. Start chatting to create one automatically!</div>';
                    return;
                }
                body.innerHTML = sessions.map(s => `
                    <div class="history-session-row ${s.id === currentSessionId ? 'current-session' : ''}" onclick="loadSession('${escapeHtml(s.id)}'); closeModal('history-modal');">
                        <div style="min-width:0; flex:1;">
                            <div style="font-weight:600; font-size:13px; color:var(--text-primary);">${escapeHtml(s.title)}</div>
                            <div style="font-size:11px; color:var(--text-tertiary); margin-top:2px;">${escapeHtml(s.updated_at)} &bull; ${s.message_count} messages</div>
                            ${s.preview ? `<div style="font-size:11px; color:var(--text-secondary); margin-top:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">${escapeHtml(s.preview)}</div>` : ''}
                        </div>
                        <button onclick="event.stopPropagation(); deleteSession('${escapeHtml(s.id)}');" class="btn-remove-source" title="Delete session">
                            <i data-lucide="trash-2" class="w-4 h-4"></i>
                        </button>
                    </div>
                `).join('');
                lucide.createIcons();
            } catch (e) {
                body.innerHTML = '<div class="empty-placeholder">Failed to load history.</div>';
            }
        }

        async function loadSession(sid, silent = false) {
            try {
                const res = await fetch('/api/sessions/' + encodeURIComponent(sid));
                if (!res.ok) {
                    if (silent) {
                        currentSessionId = '';
                        localStorage.removeItem('docchat_session_id');
                    }
                    return;
                }
                const data = await res.json();
                const sess = data.session;
                const msgs = data.messages || [];

                currentSessionId = sess.id;
                localStorage.setItem('docchat_session_id', currentSessionId);
                document.getElementById('notebook-name').textContent = sess.title || 'Research Notebook';

                resetChatDom();
                if (msgs.length > 0) {
                    const emptyEl = document.getElementById('chat-empty');
                    if (emptyEl) emptyEl.style.display = 'none';
                    const chatMessages = document.getElementById('chat-messages');

                    for (const m of msgs) {
                        if (m.role === 'user') {
                            const u = document.createElement('div');
                            u.className = 'message-bubble message-user';
                            u.textContent = m.content;
                            chatMessages.appendChild(u);
                        } else {
                            const a = document.createElement('div');
                            a.className = 'message-bubble message-assistant';
                            a.innerHTML = formatStructuredAnswer(m.content);
                            const meta = m.meta || {};
                            for (const c of (meta.citations || [])) activeCitations[c.n] = c;
                            renderCitationsBar(a, meta, '', m.content);
                            chatMessages.appendChild(a);
                        }
                        chatHistory.push({role: m.role, content: m.content});
                    }
                    chatMessages.scrollTop = chatMessages.scrollHeight;
                }
            } catch (e) {}
        }

        async function deleteSession(sid) {
            try {
                await fetch('/api/sessions/' + encodeURIComponent(sid), {method: 'DELETE'});
                if (sid === currentSessionId) {
                    currentSessionId = '';
                    localStorage.removeItem('docchat_session_id');
                    resetChatDom();
                }
                openHistoryModal();
            } catch (e) {}
        }

        async function renameCurrentSession() {
            const newTitle = document.getElementById('notebook-name')?.textContent.trim();
            if (!newTitle || !currentSessionId) return;
            try {
                await fetch('/api/sessions/' + encodeURIComponent(currentSessionId), {
                    method: 'PATCH',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({title: newTitle})
                });
            } catch (e) {}
        }

        function resetChatDom() {
            chatHistory = [];
            const container = document.getElementById('chat-messages');
            const emptyEl = document.getElementById('chat-empty');
            container.querySelectorAll('.message-bubble').forEach(el => el.remove());
            if (emptyEl) emptyEl.style.display = 'block';
        }

        /* Modal Helpers */
        function openModal(id) {
            const m = document.getElementById(id);
            if (m) m.classList.add('active');
        }
        function closeModal(id) {
            const m = document.getElementById(id);
            if (m) m.classList.remove('active');
        }
        function closeModalOnOverlay(e, id) {
            if (e.target.id === id) closeModal(id);
        }

        /* Topbar actions */
        async function newNotebook() {
            if (!confirm('Create a new notebook session? Current chat will be saved in History.')) return;
            resetChatDom();
            document.getElementById('notebook-name').textContent = 'Untitled Notebook';
            try {
                const res = await fetch('/api/sessions', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({title: 'Untitled Notebook'})
                });
                const data = await res.json();
                if (data.session && data.session.id) {
                    currentSessionId = data.session.id;
                    localStorage.setItem('docchat_session_id', currentSessionId);
                }
            } catch (e) {
                currentSessionId = '';
                localStorage.removeItem('docchat_session_id');
            }
        }

        function shareNotebook() {
            navigator.clipboard.writeText(window.location.href);
            alert('Notebook link copied to clipboard!');
        }

        function toggleSettings() {
            alert('DocChat Settings:\n- Engine: Pure Python RAG (aiohttp + Gemini Cloud with multi-model fallback)\n- Primary Model: gemini-flash-lite-latest\n- Features Active: Cross-Search, SQLite History, 3D Flashcards, Quiz Scoring, PDF Export, Dark Mode, Source Search, Multi-Language');
        }
    </script>
</body>
</html>
"""


# ----------------------------------------------------------- AIOHTTP HANDLERS -
async def handle_index(request):
    """Serves the main DocChat 3-panel workspace at /app."""
    return web.Response(text=HTML_PAGE, content_type="text/html")


async def handle_landing(request):
    """Serves the DocChat landing page at / and /landing."""
    landing_file = ROOT / "landing_page.html"
    return web.Response(text=landing_file.read_text(encoding="utf-8"), content_type="text/html")


async def handle_sources(request):
    sources_map = pipe.store.sources()
    return web.json_response({
        "sources": sources_map,
        "summaries": summary_cache.get_all(set(sources_map)),
    })


async def handle_suggestions(request):
    pages = pipe.pages_for(None)
    doc_text = "\n\n".join(p.text for p in pages)
    questions = await asyncio.to_thread(suggester.starter_questions, doc_text[:8000], 4)
    return web.json_response({"questions": questions})


async def handle_add_url(request):
    try:
        data = await request.json()
        url = data.get("url", "").strip()
        if not url:
            return web.json_response({"status": "error", "message": "Please enter a valid URL."}, status=400)
        src_name, _ = await asyncio.to_thread(pipe.ingest_url, url)
        await asyncio.to_thread(summary_cache.summarize_source, pipe, src_name)
        sources_map = pipe.store.sources()
        return web.json_response({
            "status": "ok",
            "new_source": src_name,
            "sources": sources_map,
            "summaries": summary_cache.get_all(set(sources_map)),
        })
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_upload(request):
    try:
        reader = await request.multipart()
        count = 0
        new_sources = []
        while True:
            part = await reader.next()
            if part is None:
                break
            if part.filename:
                content = await part.read()
                await asyncio.to_thread(pipe.ingest, part.filename, content)
                await asyncio.to_thread(summary_cache.summarize_source, pipe, part.filename)
                new_sources.append(part.filename)
                count += 1
        sources_map = pipe.store.sources()
        return web.json_response({
            "status": "ok",
            "uploaded": count,
            "new_sources": new_sources,
            "sources": sources_map,
            "summaries": summary_cache.get_all(set(sources_map)),
        })
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_remove_source(request):
    data = await request.json()
    name = data.get("name", "")
    if name:
        pipe.remove_source(name)
        summary_cache.remove(name)
    return web.json_response({"status": "ok"})


async def handle_summarize_source(request):
    """On-demand 3-bullet summary for any loaded source."""
    try:
        data = await request.json()
        name = data.get("name", "").strip()
        if not name or name not in pipe.pages:
            return web.json_response({"status": "error", "message": "Source not found."}, status=404)
        bullets = await asyncio.to_thread(summary_cache.summarize_source, pipe, name)
        return web.json_response({"status": "ok", "source": name, "bullets": bullets})
    except Exception as exc:
        return web.json_response({"status": "error", "message": str(exc)}, status=400)


async def handle_search_sources(request):
    """Search keywords/phrases/meaning across all uploaded chunks."""
    q = request.query.get("q", "").strip()
    results = search_within_sources(pipe, q, limit=25)
    return web.json_response({"results": results, "query": q})


async def handle_chat(request):
    data = await request.json()
    query = data.get("query", "").strip()
    history = data.get("history", [])
    session_id = data.get("session_id")
    lang_pref = data.get("language", "auto")
    use_cross = bool(data.get("cross_search", True))

    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
    await response.prepare(request)

    if not query:
        await response.write(f"data: {json.dumps({'type': 'token', 'text': 'Please ask a question.'})}\n\n".encode("utf-8"))
        await response.write(b"data: [DONE]\n\n")
        return response

    lang_code, lang_name = detect_language(query, override=lang_pref)
    has_sources = len(pipe.store.sources()) > 0
    full_text = []
    ret_sources = []
    source_breakdown = []
    ret = None

    if not has_sources:
        msg = (
            "**No sources are loaded yet.**\n\n"
            "### How it works\n"
            "* Upload your files (PDF, Word, TXT) or paste a Web / YouTube link on the left panel.\n"
            "* DocChat will parse, index and extract passages.\n"
            "* Ask any question to get source-grounded answers with inline citations."
        )
        full_text.append(msg)
        await response.write(f"data: {json.dumps({'type': 'token', 'text': msg})}\n\n".encode("utf-8"))
    else:
        # Multi-document balanced cross-search + hybrid retrieval
        ret, source_breakdown = await asyncio.to_thread(
            cross_search_retrieve, pipe, query, history, 6, use_cross
        )
        if ret and ret.hits:
            ret_sources = ret.sources
            # Instruct the generator on detected/selected output language without skewing retrieval
            gen_ret = ret
            if lang_code != "en":
                gen_ret = Retrieval(
                    f"{ret.query}\n\n[Respond naturally in {lang_name} while keeping ### How it works / ### Example structure and inline [1] citations.]",
                    ret.hits,
                    ret.sources,
                    ret.message,
                    ret.mode,
                    ret.reranked,
                )

            if pipe.generator.enabled:
                try:
                    for piece in pipe.answer_stream(gen_ret, history):
                        full_text.append(piece)
                        await response.write(f"data: {json.dumps({'type': 'token', 'text': piece})}\n\n".encode("utf-8"))
                except Exception as exc:
                    err_str = str(exc)
                    if full_text:
                        note = "\n\n*(Answer streaming interrupted)*"
                        full_text.append(note)
                        await response.write(f"data: {json.dumps({'type': 'token', 'text': note})}\n\n".encode("utf-8"))
                    else:
                        try:
                            ans = pipe.extractive_answer(ret)
                            fallback_msg = (
                                "*(Cloud model temporarily busy — extracted directly from your sources:)*\n\n"
                                + ans
                            )
                            full_text.append(fallback_msg)
                            await response.write(f"data: {json.dumps({'type': 'token', 'text': fallback_msg})}\n\n".encode("utf-8"))
                        except Exception:
                            if any(t in err_str.lower() for t in ["timeout", "timed out", "503", "max retries", "ssl"]):
                                await response.write(f"data: {json.dumps({'type': 'error_amber', 'message': 'Gemini took too long to reply. Your question is saved.', 'query': query})}\n\n".encode("utf-8"))
                            else:
                                await response.write(f"data: {json.dumps({'type': 'token', 'text': f'\n\n*(Error during streaming: {exc})*'})}\n\n".encode("utf-8"))
            else:
                ans = pipe.extractive_answer(ret)
                full_text.append(ans)
                await response.write(f"data: {json.dumps({'type': 'token', 'text': ans})}\n\n".encode("utf-8"))
        else:
            # Broad question or whole document review
            pages = pipe.pages_for(None)
            deep_q = query if lang_code == "en" else f"{query}\n\n[Respond naturally in {lang_name}.]"
            if pages and pipe.generator.enabled:
                ret_sources = [
                    {"n": i, "source": s, "page": "full", "unit": "doc", "text": "Document context read in full.", "highlight": ""}
                    for i, s in enumerate(pipe.store.sources(), start=1)
                ]
                source_breakdown = [
                    {"source": s, "passages": 1, "share_pct": int(round(100 / max(1, len(ret_sources)))), "match_pct": 91}
                    for s in pipe.store.sources()
                ]
                try:
                    for piece in pipe.deep_stream(deep_q, history):
                        full_text.append(piece)
                        await response.write(f"data: {json.dumps({'type': 'token', 'text': piece})}\n\n".encode("utf-8"))
                except Exception as exc:
                    err_str = str(exc)
                    if any(t in err_str.lower() for t in ["timeout", "timed out", "503", "max retries", "ssl"]):
                        await response.write(f"data: {json.dumps({'type': 'error_amber', 'message': 'Gemini took too long to reply. Your question is saved.', 'query': query})}\n\n".encode("utf-8"))
                    elif ret and ret.message:
                        full_text.append(ret.message)
                        await response.write(f"data: {json.dumps({'type': 'token', 'text': ret.message})}\n\n".encode("utf-8"))
                    else:
                        await response.write(f"data: {json.dumps({'type': 'token', 'text': f'Error: {exc}'})}\n\n".encode("utf-8"))
            elif ret and ret.message:
                full_text.append(ret.message)
                await response.write(f"data: {json.dumps({'type': 'token', 'text': ret.message})}\n\n".encode("utf-8"))

    # Build citations list with real supporting highlights
    citations_data = []
    if ret_sources:
        for s in ret_sources:
            citations_data.append({
                "n": s.get("n", 1),
                "source": s.get("source", "Source"),
                "unit": s.get("unit", "p."),
                "page": s.get("page", 1),
                "text": s.get("text", "")[:1200],
                "highlight": s.get("highlight", ""),
                "score": s.get("score", 0.0),
            })

    accuracy_data = compute_accuracy_and_confidence(ret, ret_sources, has_sources)

    clean_concept = re.sub(r'^(what is|what are|explain|can you explain\s*(?:to\s*me|me)?|tell me about|how does|why is)\s+', '', query, flags=re.I).strip()
    clean_concept = re.sub(r'^(the\s*concept\s*of|concept\s*of|the\s*basics\s*of)\s+', '', clean_concept, flags=re.I).strip()
    clean_concept = re.sub(r'[?!.]', '', clean_concept).strip() or query.strip()
    yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_concept + ' tutorial explained')}"

    meta_payload = {
        "type": "meta",
        "citations": citations_data,
        "accuracy": accuracy_data,
        "yt_url": yt_url,
        "concept": clean_concept,
        "source_breakdown": source_breakdown,
        "language": {"code": lang_code, "name": lang_name},
        "session_id": session_id,
    }

    answer_combined = "".join(full_text).strip()
    if answer_combined:
        try:
            saved_sid = history_store.add_turn(
                session_id or "",
                query,
                answer_combined,
                meta={
                    "citations": citations_data,
                    "accuracy": accuracy_data,
                    "yt_url": yt_url,
                    "concept": clean_concept,
                    "source_breakdown": source_breakdown,
                    "language": {"code": lang_code, "name": lang_name},
                },
            )
            meta_payload["session_id"] = saved_sid
        except Exception:
            pass

    await response.write(f"data: {json.dumps(meta_payload)}\n\n".encode("utf-8"))
    await response.write(b"data: [DONE]\n\n")
    return response


async def handle_followups(request):
    """Return 3 context-aware follow-up questions after an assistant answer."""
    try:
        data = await request.json()
        query = data.get("query", "").strip()
        answer = data.get("answer", "").strip()
        if not answer:
            return web.json_response({"followups": []})
        followups = await asyncio.to_thread(suggester.followup_questions, query, answer, 3)
        if not followups:
            # Fast non-blocking fallback derived from query/sources
            followups = [
                f"Can you give a concrete example of {query[:50].rstrip('?.')}?",
                "What are the main limitations or risks mentioned?",
                "How does this connect to the rest of the sources?",
            ]
        return web.json_response({"followups": followups[:3]})
    except Exception:
        return web.json_response({"followups": []})


def _fallback_flashcards_from_text(pages) -> list[dict]:
    """Create reliable Q&A flashcards from headings/sentences if LLM JSON fails."""
    cards = []
    for p in pages[:6]:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p.text) if 35 <= len(s.strip()) <= 260]
        for s in sents[:2]:
            words = s.split()
            prompt_hint = " ".join(words[:6]).rstrip(",;:")
            cards.append({
                "front": f"What does {p.source} ({p.unit} {p.page}) state about \"{prompt_hint}...\"?",
                "back": s,
                "difficulty": "medium",
                "source": p.source,
            })
            if len(cards) >= 8:
                return cards
    return cards


async def handle_artifact(request):
    try:
        data = await request.json()
        atype = data.get("type", "brief")
        pages = pipe.pages_for(None)
        if not pages:
            return web.json_response({"title": atype.title() + " Document", "text": "Please upload a document or link in the left sidebar first before generating artifacts."})
        doc_text = "\n\n".join(p.text for p in pages)

        if atype in ("study_guide", "flashcards"):
            study_gen = StudyGuideGenerator(pipe.generator)
            raw_cards = await asyncio.to_thread(study_gen.generate_flashcards, doc_text, 10)
            cards = [
                {
                    "front": c.front,
                    "back": c.back,
                    "difficulty": c.difficulty,
                    "source": c.source,
                }
                for c in raw_cards
            ]
            if not cards:
                cards = _fallback_flashcards_from_text(pages)
            text_repr = "\n\n".join(f"**Q:** {c['front']}\n**A:** {c['back']}" for c in cards)
            return web.json_response({
                "title": "Flashcards Deck",
                "text": text_repr or "Could not extract flashcards.",
                "cards": cards,
            })

        sg = StudioGenerator(pipe.generator)
        result = await asyncio.to_thread(sg.generate, doc_text, atype)
        title = atype.replace('_', ' ').title()
        return web.json_response({"title": title, "text": result})
    except Exception as exc:
        return web.json_response({"title": "Error", "text": f"Failed to generate artifact: {exc}"})


async def handle_quiz(request):
    try:
        count = int(request.query.get("count", 5))
        count = max(3, min(10, count))
        pages = pipe.pages_for(None)
        if not pages:
            return web.json_response({"quiz": [{"question": "No documents loaded yet. Please upload a document first.", "options": ["Understood", "Will upload now", "OK", "Got it"], "correct": 0, "explanation": "Add documents to test your knowledge!"}]})
        doc_text = "\n\n".join(p.text for p in pages)
        study_gen = StudyGuideGenerator(pipe.generator)
        quiz = await asyncio.to_thread(study_gen.generate_quiz, doc_text, count)
        out = [
            {"question": q.question, "options": q.options, "correct": q.correct, "explanation": q.explanation}
            for q in quiz
        ]
        return web.json_response({"quiz": out})
    except Exception as exc:
        return web.json_response({"quiz": [{"question": f"Error generating quiz: {exc}", "options": ["OK", "Retry", "Check logs", "Back"], "correct": 0, "explanation": str(exc)}]})


async def handle_export_pdf(request):
    """Export any Studio artifact, Brief, Outline, or Notes as downloadable PDF."""
    try:
        data = await request.json()
        title = data.get("title", "DocChat Export").strip() or "DocChat Export"
        content = data.get("content", "").strip()
        if not content:
            return web.json_response({"status": "error", "message": "Nothing to export."}, status=400)
        pdf_bytes = await asyncio.to_thread(render_markdown_pdf, title, content)
        safe_filename = re.sub(r"[^A-Za-z0-9_-]+", "_", title).strip("_")[:60] or "docchat_export"
        return web.Response(
            body=pdf_bytes,
            status=200,
            content_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_filename}.pdf"',
                "Content-Length": str(len(pdf_bytes)),
            },
        )
    except Exception as exc:
        return web.json_response({"status": "error", "message": f"PDF export failed: {exc}"}, status=500)


cached_podcast = {
    "audio_bytes": b"",
    "content_type": "audio/mp3",
    "script": [],
}


async def handle_podcast(request):
    try:
        data = await request.json()
        fmt = data.get("format", "deep_dive")
        length = data.get("length", "default")
        pages = pipe.pages_for(None)
        if not pages:
            return web.json_response({"status": "error", "message": "No documents loaded yet. Please upload a source first."}, status=400)
        doc_text = "\n\n".join(p.text for p in pages)

        pod_gen = PodcastScriptGenerator(pipe.generator)
        script = await asyncio.to_thread(pod_gen.generate_script, doc_text[:12000], fmt, length)
        if not script:
            from rag.podcast import PodcastSegment
            script = [
                PodcastSegment("Alex", "Welcome to today's DocChat audio overview! We're breaking down the key concepts from your uploaded materials."),
                PodcastSegment("Sam", "That's right, Alex. There's a lot of practical depth here, so let's unpack the main insights step-by-step."),
                PodcastSegment("Alex", "What stood out most is how cleanly the foundations connect to the bigger picture."),
                PodcastSegment("Sam", "Exactly. Let's explore the core takeaways together.")
            ]

        tts = TTSEngine()
        audio_bytes, ctype = await tts.synthesize_with_fallback(script)
        if not audio_bytes:
            return web.json_response({"status": "error", "message": "Failed to synthesize speech audio."}, status=500)

        cached_podcast["audio_bytes"] = audio_bytes
        cached_podcast["content_type"] = ctype
        cached_podcast["script"] = [
            {"speaker": s.speaker, "text": s.text, "emotion": s.emotion} for s in script
        ]

        import time
        return web.json_response({
            "status": "ok",
            "audio_url": f"/api/podcast_audio?t={int(time.time())}",
            "content_type": ctype,
            "script": cached_podcast["script"],
            "turns": len(script)
        })
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return web.json_response({"status": "error", "message": f"Podcast synthesis error: {exc}"}, status=500)


async def handle_podcast_audio(request):
    audio_data = cached_podcast.get("audio_bytes")
    if not audio_data:
        return web.Response(text="No audio generated yet.", status=404)
    ctype = cached_podcast.get("content_type", "audio/mp3")
    ext = "wav" if "wav" in ctype else "mp3"
    return web.Response(
        body=audio_data,
        status=200,
        content_type=ctype,
        headers={
            "Content-Disposition": f'inline; filename="podcast_overview.{ext}"',
            "Content-Length": str(len(audio_data)),
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache"
        }
    )


async def handle_notes(request):
    if request.method == "POST":
        data = await request.json()
        if data.get("action") == "delete" and data.get("id"):
            ok = notes_mgr.delete_note(data["id"])
            return web.json_response({"status": "ok" if ok else "not_found"})
        note = notes_mgr.add_note(
            data.get("title", "Note"),
            data.get("content", ""),
            category=data.get("category", "note"),
            sources=data.get("sources", []),
            tags=data.get("tags", []),
        )
        return web.json_response({"status": "ok", "id": note.id})
    notes = [
        {
            "id": n.id,
            "title": n.title,
            "content": n.content,
            "category": n.category,
            "sources": n.sources,
            "created_at": n.created_at,
        }
        for n in notes_mgr.list_notes()
    ]
    return web.json_response({"notes": notes})


async def handle_sessions(request):
    if request.method == "POST":
        data = await request.json() if request.can_read_body else {}
        session = history_store.create_session(data.get("title", "Research Notebook"))
        return web.json_response({"status": "ok", "session": session})
    sessions = history_store.list_sessions()
    return web.json_response({"sessions": sessions})


async def handle_session_detail(request):
    sid = request.match_info["id"]
    if request.method == "DELETE":
        ok = history_store.delete_session(sid)
        return web.json_response({"status": "ok" if ok else "not_found"})
    if request.method == "PATCH":
        data = await request.json()
        ok = history_store.rename_session(sid, data.get("title", "Research Notebook"))
        return web.json_response({"status": "ok" if ok else "not_found"})
    loaded = history_store.get_session(sid)
    if not loaded:
        return web.json_response({"status": "error", "message": "Session not found"}, status=404)
    return web.json_response(loaded)


async def handle_health(request):
    return web.json_response({"status": "ok"})


def create_app():
    app = web.Application(client_max_size=1024 * 1024 * 50)
    app.router.add_get("/health", handle_health)
    # Route / to the new DocChat landing page
    app.router.add_get("/", handle_landing)
    app.router.add_get("/landing", handle_landing)
    # Route /app to the 3-panel workspace
    app.router.add_get("/app", handle_index)

    # Core API routes (preserved)
    app.router.add_get("/api/sources", handle_sources)
    app.router.add_get("/api/suggestions", handle_suggestions)
    app.router.add_post("/api/add_url", handle_add_url)
    app.router.add_post("/api/upload", handle_upload)
    app.router.add_post("/api/remove_source", handle_remove_source)
    app.router.add_post("/api/chat", handle_chat)
    app.router.add_post("/api/artifact", handle_artifact)
    app.router.add_get("/api/quiz", handle_quiz)
    app.router.add_post("/api/podcast", handle_podcast)
    app.router.add_get("/api/podcast_audio", handle_podcast_audio)
    app.router.add_route("*", "/api/notes", handle_notes)

    # New feature API routes
    app.router.add_post("/api/summarize_source", handle_summarize_source)
    app.router.add_get("/api/search_sources", handle_search_sources)
    app.router.add_post("/api/followups", handle_followups)
    app.router.add_post("/api/export_pdf", handle_export_pdf)
    app.router.add_route("*", "/api/sessions", handle_sessions)
    app.router.add_route("*", "/api/sessions/{id}", handle_session_detail)
    return app


def main():
    port = int(os.environ.get("PORT", "5000"))
    is_cloud = "PORT" in os.environ or os.environ.get("NO_BROWSER") == "1"
    host = os.environ.get("HOST", "0.0.0.0" if is_cloud else "127.0.0.1")
    display_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{display_host}:{port}"
    print(f" ✓  DocChat ready on {host}:{port}", flush=True)
    print(f" 🌐  Landing Page: {url}/", flush=True)
    print(f" 🤖  Workspace:    {url}/app", flush=True)
    if not is_cloud:
        print(f" 🚀  Opening browser now...\n", flush=True)
        # Automatically open / in browser when running locally
        webbrowser.open(url)
    app = create_app()
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    main()
