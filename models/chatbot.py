"""Bilingual (Hindi & English) retrieval-based agricultural chatbot engine."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "chatbot_kb.json",
)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u097F]", re.UNICODE)

# Common Roman-Hindi (Hinglish) tokens so typed Hinglish queries map to Hindi responses in auto mode.
_HINGLISH_HINTS = {
    "kya", "kaise", "kab", "kaun", "kitna", "kahan", "kyu", "kyun",
    "fasal", "khad", "mitti", "kheti", "buwai", "sinchai", "rog", "yojana",
    "gehu", "gehun", "dhan", "tamatar", "sarson", "makka", "namaste", "namaskar",
    "madad", "batao", "bataiye", "chahiye", "kare", "karen",
}

_FALLBACK_RESPONSES = {
    "en": (
        "I could not find verified agricultural information for that specific query in my knowledge base. "
        "Please ask about Indian crop seasons (Kharif/Rabi), wheat, rice, tomato, maize, mustard, soil NPK & pH, "
        "fertilizers (Urea/DAP/MOP), blight diseases, irrigation, or government schemes (PM-KISAN, PMFBY)."
    ),
    "hi": (
        "मुझे इस विषय पर अपने कृषि ज्ञान भंडार में सटीक जानकारी नहीं मिली। "
        "कृपया भारत की फसल ऋतुओं (खरीफ/रबी), गेहूं, धान, टमाटर, मक्का, सरसों, मिट्टी के NPK व pH, "
        "खाद (यूरिया/डीएपी/पोटाश), झुलसा रोग, सिंचाई या सरकारी योजनाओं (PM-KISAN, PMFBY) से जुड़ा प्रश्न पूछें।"
    ),
}


def normalize_text(text: str) -> str:
    """Lowercase and strip punctuation while preserving Devanagari characters."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def detect_language(text: str) -> str:
    """Detect whether text is Hindi ('hi') or English ('en')."""
    if _DEVANAGARI_RE.search(text):
        return "hi"
    tokens = set(normalize_text(text).split())
    if tokens & _HINGLISH_HINTS:
        return "hi"
    return "en"


class AgriculturalChatbot:
    """Retrieval-based bilingual chatbot backed by a curated JSON knowledge base."""

    def __init__(self, kb_path: str = KB_PATH, min_confidence: float = 0.14) -> None:
        self.kb_path = kb_path
        self.min_confidence = min_confidence
        self.entries: list[dict[str, Any]] = []
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.word_matrix = None
        self.char_matrix = None
        self._load_kb()

    def _load_kb(self) -> None:
        with open(self.kb_path, "r", encoding="utf-8") as f:
            self.entries = json.load(f)

        corpus = []
        for item in self.entries:
            tags_text = " ".join(item.get("tags", []))
            doc = " ".join([
                item.get("question_en", ""),
                item.get("question_hi", ""),
                tags_text,
                tags_text,  # Boost keyword/tag weight during TF-IDF retrieval
                item.get("category", ""),
            ])
            corpus.append(normalize_text(doc))

        if corpus:
            self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            self.word_matrix = self.word_vectorizer.fit_transform(corpus)
            self.char_vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
            self.char_matrix = self.char_vectorizer.fit_transform(corpus)

    def _tag_overlap_bonus(self, norm_query: str, entry: dict[str, Any]) -> float:
        """Compute a small bonus when query contains curated domain tags."""
        query_tokens = set(norm_query.split())
        best_bonus = 0.0
        for raw_tag in entry.get("tags", []):
            tag = normalize_text(raw_tag)
            if not tag:
                continue
            if " " in tag and tag in norm_query:
                best_bonus = max(best_bonus, 0.25)
            elif tag in query_tokens:
                best_bonus = max(best_bonus, 0.18)
        return best_bonus

    def ask(self, query: str, preferred_language: str = "auto") -> dict[str, Any]:
        """Return a grounded bilingual response and retrieval metadata."""
        start = time.perf_counter()
        raw_query = (query or "").strip()
        lang = preferred_language if preferred_language in {"en", "hi"} else detect_language(raw_query)

        if not raw_query or not self.entries or self.word_vectorizer is None or self.char_vectorizer is None:
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {
                "reply": _FALLBACK_RESPONSES[lang],
                "language": lang,
                "category": "fallback",
                "confidence": 0.0,
                "matched_id": None,
                "is_fallback": True,
                "response_time_ms": elapsed_ms,
            }

        norm_query = normalize_text(raw_query)
        q_word = self.word_vectorizer.transform([norm_query])
        q_char = self.char_vectorizer.transform([norm_query])

        word_scores = cosine_similarity(q_word, self.word_matrix)[0]
        char_scores = cosine_similarity(q_char, self.char_matrix)[0]

        best_idx = 0
        best_score = -1.0
        for idx, entry in enumerate(self.entries):
            combined = 0.55 * float(word_scores[idx]) + 0.45 * float(char_scores[idx])
            combined += self._tag_overlap_bonus(norm_query, entry)
            if combined > best_score:
                best_score = combined
                best_idx = idx

        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        confidence = round(min(best_score, 1.0), 4)

        if best_score < self.min_confidence:
            return {
                "reply": _FALLBACK_RESPONSES[lang],
                "language": lang,
                "category": "fallback",
                "confidence": confidence,
                "matched_id": None,
                "is_fallback": True,
                "response_time_ms": elapsed_ms,
            }

        matched = self.entries[best_idx]
        answer_key = "answer_hi" if lang == "hi" else "answer_en"
        return {
            "reply": matched.get(answer_key) or matched.get("answer_en", ""),
            "language": lang,
            "category": matched.get("category", "general"),
            "confidence": confidence,
            "matched_id": matched.get("id"),
            "is_fallback": False,
            "response_time_ms": elapsed_ms,
        }


_chatbot_instance: AgriculturalChatbot | None = None


def get_chatbot() -> AgriculturalChatbot:
    """Return a cached AgriculturalChatbot instance."""
    global _chatbot_instance
    if _chatbot_instance is None:
        _chatbot_instance = AgriculturalChatbot()
    return _chatbot_instance
