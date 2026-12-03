"""NotebookLM Terminal CLI: Chat and research with your documents using pure Python (No Streamlit).
Run: python main.py
"""

from __future__ import annotations

import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rag import library
from rag.notes import NotesManager
from rag.pipeline import RAGPipeline
from rag.podcast import PODCAST_FORMATS, PodcastScriptGenerator
from rag.studyguide import StudyGuideGenerator
from rag.suggestions import QuestionSuggester
from rag.summaries import SUMMARY_TYPES, StudioGenerator
from rag.tts import TTSEngine, available as tts_available


# Terminal ANSI Colors
class Colors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def print_banner(pipe: RAGPipeline, collection: str) -> None:
    sources = pipe.store.sources()
    total_chunks = sum(sources.values())
    print(f"\n{Colors.CYAN}{Colors.BOLD}======================================================================{Colors.RESET}")
    print(f"{Colors.GREEN}{Colors.BOLD}   📓 NOTEBOOKLM TERMINAL RESEARCH ASSISTANT (Pure Python CLI){Colors.RESET}")
    print(f"{Colors.CYAN}======================================================================{Colors.RESET}")
    print(f" {Colors.DIM}Notebook:{Colors.RESET}   {Colors.BOLD}{collection}{Colors.RESET}")
    print(f" {Colors.DIM}AI Model:{Colors.RESET}   {Colors.YELLOW}{pipe.generator.describe()}{Colors.RESET}")
    print(f" {Colors.DIM}Sources:{Colors.RESET}    {len(sources)} document(s) ({total_chunks} chunks)")
    print(f"{Colors.CYAN}----------------------------------------------------------------------{Colors.RESET}")
    print(f" {Colors.DIM}Commands: /add <file|url> | /sources | /summary | /podcast | /quiz | /help | /exit{Colors.RESET}")
    print(f"{Colors.CYAN}======================================================================{Colors.RESET}\n")


def print_references(sources: list[dict], query: str) -> None:
    if not sources:
        return

    print(f"\n{Colors.BLUE}{Colors.BOLD}📚 References & Citations:{Colors.RESET}")
    for s in sources:
        n = s.get("n", 1)
        src = s.get("source", "")
        pg = s.get("page", "")
        unit = s.get("unit", "p.")
        pg_str = f" ({unit} {pg})" if pg else ""
        score_str = f" [score: {s['score']}]" if s.get("score") is not None else ""
        print(f"  {Colors.CYAN}[{n}]{Colors.RESET} {Colors.BOLD}{src}{Colors.RESET}{pg_str}{score_str}")

        text = s.get("highlight") or s.get("text", "")
        clean_text = text.strip().replace("\n", " ")[:160]
        print(f"      {Colors.DIM}\"{clean_text}...\"{Colors.RESET}")

    # Video Learning Recommendation
    clean_q = re.sub(r"^(what is|what are|explain|can you explain|tell me about|how does|why is)\s+", "", query, flags=re.I).strip()
    clean_q = re.sub(r"[?!.]", "", clean_q).strip() or query.strip()
    yt_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_q + ' tutorial explained')}"

    print(f"\n{Colors.MAGENTA}{Colors.BOLD}📺 Video Recommendations:{Colors.RESET}")
    for s in sources:
        src = s.get("source", "")
        if "youtube" in src.lower():
            m = re.search(r"YouTube\s+([\w-]{11})", src, re.I) or re.search(r"([\w-]{11})", src)
            if m:
                vid = m.group(1)
                time_s = ""
                m_min = re.search(r"\d+", str(s.get("page", "")))
                if m_min:
                    time_s = f"&t={int(m_min.group(0)) * 60}s"
                print(f"  ▶️  Source Video: https://www.youtube.com/watch?v={vid}{time_s}")
    print(f"  🔍 Recommended Tutorial: {yt_url}")


def handle_add_source(pipe: RAGPipeline, target: str) -> None:
    target = target.strip()
    if not target:
        print(f"{Colors.RED}Usage: /add <file path or URL>{Colors.RESET}")
        return

    # Check if URL
    if target.startswith("http://") or target.startswith("https://"):
        print(f"{Colors.YELLOW}Fetching and indexing URL: {target}...{Colors.RESET}")
        try:
            name, n = pipe.ingest_url(target)
            print(f"{Colors.GREEN}✓ Added '{name}' ({n} chunks).{Colors.RESET}")
        except Exception as e:
            print(f"{Colors.RED}Failed to ingest link: {e}{Colors.RESET}")
        return

    # File path
    p = Path(target.strip('"').strip("'"))
    if not p.exists():
        p = ROOT / target.strip('"').strip("'")
    if not p.exists():
        print(f"{Colors.RED}File not found: {target}{Colors.RESET}")
        return

    print(f"{Colors.YELLOW}Ingesting file: {p.name}...{Colors.RESET}")
    try:
        n = pipe.ingest(p.name, p.read_bytes())
        print(f"{Colors.GREEN}✓ Added '{p.name}' ({n} chunks).{Colors.RESET}")
    except Exception as e:
        print(f"{Colors.RED}Failed to ingest file: {e}{Colors.RESET}")


def handle_summary(pipe: RAGPipeline) -> None:
    sources = pipe.store.sources()
    if not sources:
        print(f"{Colors.RED}Please add documents first with /add <file|url>{Colors.RESET}")
        return

    doc_text = "\n\n".join(p.text for p in pipe.pages_for(None))
    print(f"\n{Colors.BOLD}Select Summary Format:{Colors.RESET}")
    types = list(SUMMARY_TYPES.keys())
    for i, t in enumerate(types, 1):
        print(f"  {i}. {t.upper():<10} - {SUMMARY_TYPES[t]}")

    choice = input(f"\n{Colors.CYAN}Enter number (1-{len(types)}) [Default: 1]: {Colors.RESET}").strip()
    idx = int(choice) - 1 if choice.isdigit() and 1 <= int(choice) <= len(types) else 0
    selected_type = types[idx]

    sg = StudioGenerator(pipe.generator)
    print(f"\n{Colors.YELLOW}Generating {selected_type.upper()} with Google Gemini...{Colors.RESET}\n")
    for piece in sg.generate_stream(doc_text, output_type=selected_type):
        sys.stdout.write(piece)
        sys.stdout.flush()
    print("\n")


def handle_podcast(pipe: RAGPipeline, collection: str) -> None:
    sources = pipe.store.sources()
    if not sources:
        print(f"{Colors.RED}Please add documents first with /add <file|url>{Colors.RESET}")
        return

    doc_text = "\n\n".join(p.text for p in pipe.pages_for(None))
    print(f"\n{Colors.BOLD}🎙️ NotebookLM Podcast Generator (Two AI Hosts: Alex & Sam){Colors.RESET}")
    print("1. Deep Dive (Lively two-host discussion)")
    print("2. The Brief (Solo quick overview)")
    print("3. The Critique (Constructive feedback)")
    print("4. The Debate (Two perspectives)")

    choice = input(f"{Colors.CYAN}Select format (1-4) [Default: 1]: {Colors.RESET}").strip()
    fmt_map = {"1": "deep_dive", "2": "the_brief", "3": "the_critique", "4": "the_debate"}
    selected_fmt = fmt_map.get(choice, "deep_dive")

    pod_gen = PodcastScriptGenerator(pipe.generator)
    print(f"\n{Colors.YELLOW}Writing dialogue script...{Colors.RESET}")
    script = pod_gen.generate_script(doc_text, format_type=selected_fmt)
    if not script:
        print(f"{Colors.RED}Could not generate script.{Colors.RESET}")
        return

    print(f"{Colors.GREEN}✓ Created {len(script)} turns (~{pod_gen.estimate_duration_minutes(script)} min speaking time).{Colors.RESET}\n")
    for s in script[:6]:
        badge = f"{Colors.CYAN}Alex{Colors.RESET}" if s.speaker.lower() == "alex" else f"{Colors.MAGENTA}Sam{Colors.RESET}"
        print(f"{badge}: {s.text}\n")

    if tts_available():
        make_audio = input(f"{Colors.YELLOW}Synthesize neural audio MP3? (y/n) [Default: y]: {Colors.RESET}").strip().lower()
        if make_audio in ("", "y", "yes"):
            tts = TTSEngine()
            print(f"{Colors.YELLOW}Synthesizing neural voices with edge-tts...{Colors.RESET}")

            def p_cb(cur, tot):
                sys.stdout.write(f"\rVoicing line {cur}/{tot}...")
                sys.stdout.flush()

            audio_bytes = tts.synthesize_all(script, progress_cb=p_cb)
            out_file = ROOT / f"podcast_{collection}.mp3"
            out_file.write_bytes(audio_bytes)
            print(f"\n{Colors.GREEN}✓ Audio saved to: {out_file.resolve()}{Colors.RESET}")


def handle_quiz(pipe: RAGPipeline) -> None:
    sources = pipe.store.sources()
    if not sources:
        print(f"{Colors.RED}Please add documents first with /add <file|url>{Colors.RESET}")
        return

    doc_text = "\n\n".join(p.text for p in pipe.pages_for(None))
    study_gen = StudyGuideGenerator(pipe.generator)
    print(f"\n{Colors.YELLOW}Creating interactive multiple choice quiz...{Colors.RESET}")
    quiz = study_gen.generate_quiz(doc_text, count=5)
    if not quiz:
        print(f"{Colors.RED}Could not generate quiz questions.{Colors.RESET}")
        return

    score = 0
    print(f"\n{Colors.BOLD}🎓 Interactive Practice Quiz (5 Questions){Colors.RESET}\n")
    for i, q in enumerate(quiz, 1):
        print(f"{Colors.BOLD}Q{i}: {q.question}{Colors.RESET}")
        for opt_idx, opt in enumerate(q.options):
            letter = chr(ord('A') + opt_idx)
            print(f"   {letter}. {opt}")

        ans = input(f"{Colors.CYAN}Your answer (A/B/C/D): {Colors.RESET}").strip().upper()
        chosen_idx = ord(ans) - ord('A') if ans and len(ans) == 1 else -1

        if chosen_idx == q.correct:
            print(f"{Colors.GREEN}✓ Correct! {q.explanation}{Colors.RESET}\n")
            score += 1
        else:
            correct_letter = chr(ord('A') + q.correct)
            print(f"{Colors.RED}✗ Incorrect. Correct: {correct_letter}. {q.options[q.correct]}{Colors.RESET}")
            print(f"  {q.explanation}\n")

    print(f"{Colors.CYAN}{Colors.BOLD}Quiz Complete! Final Score: {score}/{len(quiz)}{Colors.RESET}\n")


def ask_one_shot(pipe: RAGPipeline, question: str, collection: str) -> None:
    sources = pipe.store.sources()
    if not sources:
        print(f"{Colors.YELLOW}No documents loaded yet. Use: python main.py --add <path or URL>{Colors.RESET}")
        return

    print(f"\n{Colors.BOLD}{Colors.CYAN}Q: {question}{Colors.RESET}\n")
    print(f"{Colors.BOLD}{Colors.GREEN}Answer: {Colors.RESET}", end="", flush=True)

    sources_out = []
    answer_pieces = []
    plan = pipe.deep_plan(None) if pipe.generator.enabled else "rag"

    if pipe.generator.enabled and plan != "rag":
        for piece in pipe.deep_stream(question, [], None):
            sys.stdout.write(piece)
            sys.stdout.flush()
            answer_pieces.append(piece)
        sources_out = [
            {"n": i, "source": name, "page": "full", "unit": "doc", "text": "Read complete text."}
            for i, name in enumerate(sources.keys(), start=1)
        ]
    else:
        ret = pipe.retrieve(question, [], k=4, mode="hybrid")
        if ret.message:
            print(ret.message)
            answer_pieces.append(ret.message)
        elif pipe.generator.enabled:
            for piece in pipe.answer_stream(ret, []):
                sys.stdout.write(piece)
                sys.stdout.flush()
                answer_pieces.append(piece)
        else:
            ext = pipe.extractive_answer(ret)
            print(ext)
            answer_pieces.append(ext)
        sources_out = ret.sources

    print()
    print_references(sources_out, question)


def main() -> None:
    collection = "default"
    pipe = RAGPipeline(index_dir=library.path_for(collection), collection=collection)
    notes_mgr = NotesManager(library.path_for(collection))
    suggester = QuestionSuggester(pipe.generator)

    # CLI Argument Flags
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg in ("--help", "-h"):
            print(f"""
{Colors.BOLD}NotebookLM Terminal CLI Usage:{Colors.RESET}
  python main.py                     - Start interactive chat
  python main.py "Your question?"    - Ask a single question directly
  python main.py --add <path|url>    - Index a document or link
  python main.py --sources           - List all indexed sources
  python main.py --summary           - Generate executive summary
  python main.py --podcast           - Generate 2-host audio podcast
  python main.py --quiz              - Run interactive quiz
""")
            return
        if arg == "--add" and len(sys.argv) > 2:
            handle_add_source(pipe, sys.argv[2])
            return
        if arg in ("--sources", "-s"):
            sources = pipe.store.sources()
            print(f"\n{Colors.BOLD}Indexed Sources in '{collection}':{Colors.RESET}")
            for name, cnt in sources.items():
                print(f"  • {name:<40} ({cnt} chunks)")
            print()
            return
        if arg == "--summary":
            handle_summary(pipe)
            return
        if arg == "--podcast":
            handle_podcast(pipe, collection)
            return
        if arg == "--quiz":
            handle_quiz(pipe)
            return
        # If it's a raw string, treat as a direct question
        if not arg.startswith("-"):
            ask_one_shot(pipe, " ".join(sys.argv[1:]), collection)
            return

    print_banner(pipe, collection)

    history: list[dict] = []

    while True:
        try:
            user_input = input(f"{Colors.BOLD}{Colors.GREEN}You > {Colors.RESET}").strip()
            if not user_input:
                continue

            # Command handling
            if user_input in ("/exit", "/quit", "exit", "quit"):
                print(f"{Colors.CYAN}Exiting NotebookLM. Happy researching!{Colors.RESET}")
                break

            if user_input.startswith("/add"):
                parts = user_input.split(maxsplit=1)
                if len(parts) > 1:
                    handle_add_source(pipe, parts[1])
                else:
                    target = input(f"{Colors.CYAN}Enter file path or URL: {Colors.RESET}").strip()
                    handle_add_source(pipe, target)
                continue

            if user_input in ("/sources", "/docs"):
                sources = pipe.store.sources()
                print(f"\n{Colors.BOLD}Indexed Sources in '{collection}':{Colors.RESET}")
                for name, cnt in sources.items():
                    print(f"  • {name:<40} ({cnt} chunks)")
                print()
                continue

            if user_input == "/summary":
                handle_summary(pipe)
                continue

            if user_input == "/podcast":
                handle_podcast(pipe, collection)
                continue

            if user_input == "/quiz":
                handle_quiz(pipe)
                continue

            if user_input in ("/notes", "/note"):
                notes = notes_mgr.list_notes()
                print(f"\n{Colors.BOLD}Saved Notes ({len(notes)}):{Colors.RESET}")
                for n in notes:
                    print(f"  📌 {Colors.BOLD}{n.title}{Colors.RESET} [{n.category}] ({n.created_at})")
                    print(f"     {n.content[:150]}...\n")
                continue

            if user_input in ("/clear", "/reset"):
                history = []
                print(f"{Colors.YELLOW}Chat history cleared.{Colors.RESET}\n")
                continue

            if user_input in ("/help", "/?"):
                print(f"""
{Colors.BOLD}Available Commands:{Colors.RESET}
  {Colors.CYAN}/add <file|url>{Colors.RESET}   - Ingest a PDF, DOCX, TXT, web page, or YouTube video
  {Colors.CYAN}/sources{Colors.RESET}          - List all indexed documents in current notebook
  {Colors.CYAN}/summary{Colors.RESET}          - Generate Executive Brief, Outline, Timeline, FAQ, etc.
  {Colors.CYAN}/podcast{Colors.RESET}          - Generate 2-host audio podcast script and MP3
  {Colors.CYAN}/quiz{Colors.RESET}             - Run an interactive practice quiz on your documents
  {Colors.CYAN}/notes{Colors.RESET}            - View your saved research notes
  {Colors.CYAN}/clear{Colors.RESET}            - Clear conversation history
  {Colors.CYAN}/exit{Colors.RESET}             - Exit
""")
                continue

            # Standard Research Query
            sources = pipe.store.sources()
            if not sources:
                print(f"{Colors.YELLOW}No documents loaded yet. Use /add <file or url> to add a source.{Colors.RESET}\n")
                continue

            print(f"\n{Colors.BOLD}{Colors.CYAN}NotebookLM > {Colors.RESET}", end="", flush=True)

            history.append({"role": "user", "content": user_input})
            sources_out = []
            answer_pieces = []

            plan = pipe.deep_plan(None) if pipe.generator.enabled else "rag"

            if pipe.generator.enabled and plan != "rag":
                # Whole-document read
                for piece in pipe.deep_stream(user_input, history[:-1], None):
                    sys.stdout.write(piece)
                    sys.stdout.flush()
                    answer_pieces.append(piece)
                sources_out = [
                    {"n": i, "source": name, "page": "full", "unit": "doc", "text": "Read complete text."}
                    for i, name in enumerate(sources.keys(), start=1)
                ]
            else:
                # Hybrid RAG search
                ret = pipe.retrieve(user_input, history[:-1], k=4, mode="hybrid")
                if ret.message:
                    print(ret.message)
                    answer_pieces.append(ret.message)
                elif pipe.generator.enabled:
                    for piece in pipe.answer_stream(ret, history[:-1]):
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                        answer_pieces.append(piece)
                else:
                    ext = pipe.extractive_answer(ret)
                    print(ext)
                    answer_pieces.append(ext)
                sources_out = ret.sources

            full_answer = "".join(answer_pieces)
            history.append({"role": "assistant", "content": full_answer})

            # Print References and Video Recommendations
            print_references(sources_out, user_input)

            # Propose follow-up suggested questions
            if pipe.generator.enabled and full_answer:
                followups = suggester.followup_questions(user_input, full_answer, count=3)
                if followups:
                    print(f"\n{Colors.YELLOW}💡 Suggested Next Questions:{Colors.RESET}")
                    for q in followups:
                        print(f"  • {q}")

            print()

        except (KeyboardInterrupt, EOFError):
            print(f"\n{Colors.CYAN}Exiting. Goodbye!{Colors.RESET}")
            break


if __name__ == "__main__":
    main()
