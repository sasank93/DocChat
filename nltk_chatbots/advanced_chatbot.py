"""Advanced NLTK chatbot.

Features
  * Text preprocessing: tokenizing, number normalisation, lemmatizing
  * Intent classification: NLTK Naive Bayes on unigram + bigram features
  * Confidence threshold, then a fuzzy-match fallback, then smart fallbacks
  * Conversation memory: remembers your name, last intent, recent history
  * Follow-ups: "yes" after a joke gives another joke
  * Sentiment awareness: VADER adds empathy when you sound upset
  * Skills: time, date, safe calculator
  * Optional JSONL chat log

Setup:   pip install nltk
Run:     python advanced_chatbot.py
Options: --debug (show intent + confidence), --log chat_log.jsonl, --demo
"""

import argparse
import ast
import difflib
import json
import operator
import random
import re
import sys
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import nltk
from nltk.classify import NaiveBayesClassifier
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "vader_lexicon": "sentiment/vader_lexicon.zip",
}


def ensure_nltk_data() -> None:
    """Download any missing NLTK data (needs internet the first time only)."""
    for package, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


# --------------------------------------------------------------------------
# Safe calculator (no eval on user input)
# --------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_WORD_OPS = [
    (r"to the power of|power", "**"),
    (r"\^", "**"),
    (r"multiplied by|times", "*"),
    (r"(?<=\d)\s*x\s*(?=\d)", "*"),
    (r"divided by|over", "/"),
    (r"plus", "+"),
    (r"minus", "-"),
]


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def extract_expression(text: str) -> str:
    """Pull the longest arithmetic expression out of a sentence."""
    t = text.lower()
    for pattern, replacement in _WORD_OPS:
        t = re.sub(pattern, replacement, t)
    best = ""
    for candidate in re.findall(r"[\d.()+\-*/\s]+", t):
        candidate = candidate.strip()
        if (
            re.search(r"\d", candidate)
            and re.search(r"[+\-*/]", candidate)
            and len(candidate) > len(best)
        ):
            best = candidate
    return best


# --------------------------------------------------------------------------
# Bot
# --------------------------------------------------------------------------
@dataclass
class State:
    name: str = ""
    last_intent: str = ""
    fallback_count: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=10))


class Chatbot:
    CONFIDENCE_THRESHOLD = 0.6
    FUZZY_CUTOFF = 0.8
    NO_EMPATHY_FOR = {"goodbye", "feeling_negative", "thanks"}

    def __init__(self, intents_path: str, debug: bool = False, log_path: str = ""):
        data = json.loads(Path(intents_path).read_text(encoding="utf-8"))
        self.intents = {i["tag"]: i for i in data["intents"]}
        self.fallbacks = data["fallback"]
        self.empathy = data["empathy"]
        self.debug = debug
        self.log_path = log_path
        self.last_debug = ""
        self.state = State()
        self.lemmatizer = WordNetLemmatizer()
        try:
            self.sentiment = SentimentIntensityAnalyzer()
        except LookupError:
            self.sentiment = None
        self.actions = {
            "remember_name": self._remember_name,
            "recall_name": self._recall_name,
            "time": self._time,
            "date": self._date,
            "calc": self._calc,
        }
        self._train()

    # ---- NLP pipeline -----------------------------------------------------
    def _tokens(self, text: str) -> list:
        t = text.lower()
        for symbol, word in (("+", " plus "), ("*", " times "), ("/", " divided "), ("^", " power ")):
            t = t.replace(symbol, word)
        t = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " minus ", t)
        t = re.sub(r"\d+(?:\.\d+)?", " num ", t)
        tokens = [w for w in word_tokenize(t) if w.isalpha()]
        return [self.lemmatizer.lemmatize(self.lemmatizer.lemmatize(w), "v") for w in tokens]

    def _features(self, tokens: list) -> dict:
        feats = {f"w:{t}": True for t in tokens if t in self.unigrams}
        for a, b in zip(tokens, tokens[1:]):
            if (a, b) in self.bigrams:
                feats[f"b:{a}_{b}"] = True
        return feats

    def _train(self) -> None:
        samples = []
        self.unigrams, self.bigrams, self.pattern_index = set(), set(), []
        for tag, intent in self.intents.items():
            for pattern in intent["patterns"]:
                toks = self._tokens(pattern.replace("{name}", ""))
                if not toks:
                    continue
                self.unigrams.update(toks)
                self.bigrams.update(zip(toks, toks[1:]))
                samples.append((toks, tag))
                self.pattern_index.append((" ".join(toks), tag))
        training = [(self._features(toks), tag) for toks, tag in samples]
        self.classifier = NaiveBayesClassifier.train(training)

    def classify(self, text: str):
        toks = self._tokens(text)
        feats = self._features(toks)
        if not feats:
            return None, 0.0
        dist = self.classifier.prob_classify(feats)
        tag = dist.max()
        return tag, dist.prob(tag)

    def _fuzzy_match(self, text: str):
        norm = " ".join(self._tokens(text))
        if not norm:
            return None
        patterns = [p for p, _ in self.pattern_index]
        match = difflib.get_close_matches(norm, patterns, n=1, cutoff=self.FUZZY_CUTOFF)
        if match:
            return next(tag for p, tag in self.pattern_index if p == match[0])
        return None

    # ---- skills -------------------------------------------------------------
    def _remember_name(self, text: str):
        m = re.search(
            r"(?:my name is|my name's|call me|name is)\s+([A-Za-z][A-Za-z'\-]*)", text, re.I
        )
        if not m:
            return "What should I call you?"
        self.state.name = m.group(1).capitalize()
        return f"Nice to meet you, {self.state.name}!"

    def _recall_name(self, text: str):
        if self.state.name:
            return f"You told me your name is {self.state.name}."
        return None

    def _time(self, text: str):
        return datetime.now().strftime("It's %I:%M %p.")

    def _date(self, text: str):
        return datetime.now().strftime("Today is %A, %d %B %Y.")

    def _calc(self, text: str):
        expr = extract_expression(text)
        if not expr:
            return None
        try:
            result = _safe_eval(ast.parse(expr, mode="eval"))
        except ZeroDivisionError:
            return "I can't divide by zero."
        except (SyntaxError, ValueError, OverflowError):
            return "I couldn't work that expression out."
        if isinstance(result, float):
            result = int(result) if result.is_integer() else round(result, 6)
        return f"{expr} = {result}"

    # ---- response logic -----------------------------------------------------
    def _say(self, intent: dict) -> str:
        reply = random.choice(intent["responses"])
        return reply.replace("{name}", self.state.name or "there")

    def respond(self, text: str) -> str:
        tag, conf = self.classify(text)
        source = "classifier"
        if tag is None or conf < self.CONFIDENCE_THRESHOLD:
            fuzzy = self._fuzzy_match(text)
            if fuzzy:
                tag, source = fuzzy, "fuzzy"
            else:
                tag = None

        if tag is None:
            reply = self._fallback()
            self._finish(text, reply, "fallback", conf, "none")
            return reply
        self.state.fallback_count = 0

        intent = self.intents[tag]
        follow = intent.get("follow_up", {})
        if self.state.last_intent in follow:
            tag = follow[self.state.last_intent]
            intent = self.intents[tag]

        reply = None
        action = intent.get("action")
        if action:
            reply = self.actions[action](text)
        if reply is None:
            reply = self._say(intent)
        if intent.get("suggest_follow_up"):
            reply += " " + intent["suggest_follow_up"]

        if self.sentiment and tag not in self.NO_EMPATHY_FOR:
            if self.sentiment.polarity_scores(text)["compound"] <= -0.5:
                reply = random.choice(self.empathy) + " " + reply

        self._finish(text, reply, tag, conf, source)
        return reply

    def _fallback(self) -> str:
        self.state.fallback_count += 1
        if self.state.fallback_count >= 2:
            return (
                "I'm still not following. I can chat, tell the time and date, "
                "do math, tell jokes and remember your name."
            )
        return random.choice(self.fallbacks)

    def _finish(self, text, reply, tag, conf, source) -> None:
        self.state.last_intent = tag
        self.state.history.append((text, reply))
        self.last_debug = f"[intent={tag} confidence={conf:.2f} via={source}]"
        if self.log_path:
            entry = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "user": text,
                "bot": reply,
                "intent": tag,
                "confidence": round(conf, 3),
            }
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    def reset(self) -> None:
        self.state = State()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
HELP = "Commands: /help  /reset (forget everything)  /debug (toggle details)  /history  quit"

DEMO_INPUTS = [
    "hello",
    "my name is Asha",
    "what is my name",
    "what time is it",
    "how much is (3 + 4) * 2",
    "what's 2 to the power of 10",
    "tell me a joke",
    "yes",
    "i feel really stressed today",
    "asdf qwerty",
    "bye",
]


def run_demo(bot: Chatbot) -> None:
    for line in DEMO_INPUTS:
        print(f"You: {line}")
        print(f"Bot: {bot.respond(line)}  {bot.last_debug}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced NLTK chatbot")
    parser.add_argument("--intents", default=str(Path(__file__).with_name("intents.json")))
    parser.add_argument("--debug", action="store_true", help="show intent and confidence")
    parser.add_argument("--log", default="", help="append the conversation to this JSONL file")
    parser.add_argument("--demo", action="store_true", help="run a scripted sample conversation")
    args = parser.parse_args()

    ensure_nltk_data()
    bot = Chatbot(args.intents, debug=args.debug, log_path=args.log)

    if args.demo:
        run_demo(bot)
        return

    print("Nova: Hi! I'm Nova. " + HELP)
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nNova: Goodbye!")
            break
        if not text:
            continue
        cmd = text.lower()
        if cmd == "/help":
            print("Nova:", HELP)
            continue
        if cmd == "/reset":
            bot.reset()
            print("Nova: Memory cleared.")
            continue
        if cmd == "/debug":
            bot.debug = not bot.debug
            print(f"Nova: Debug {'on' if bot.debug else 'off'}.")
            continue
        if cmd == "/history":
            for user, reply in bot.state.history:
                print(f"  You: {user}\n  Nova: {reply}")
            continue

        print("Nova:", bot.respond(text))
        if bot.debug:
            print("      ", bot.last_debug)
        if bot.state.last_intent == "goodbye":
            break


if __name__ == "__main__":
    main()
