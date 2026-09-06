"""
Agricultural domain tokenization for BM25 keyword search.

Preserves scientific nomenclature (e.g., 'Alternaria solani'), hyphenated terms,
compound chemical names, and disease identifiers without over-stemming.
"""

from __future__ import annotations

import re

# Minimal closed-class stopwords that carry zero agronomic signal
DEFAULT_STOPWORDS: set[str] = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "with",
    "by",
    "from",
    "that",
    "this",
    "it",
    "as",
    "and",
    "or",
    "be",
    "been",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
}

# Regex to capture words, hyphenated compounds (e.g. 'early-blight'),
# and underscored identifiers (e.g. 'tomato___early_blight')
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    Tokenize agricultural text into normalized terms.
    
    Preserves:
    - Scientific pathogen names (e.g. 'Alternaria solani' -> ['alternaria', 'solani'])
    - Hyphenated or compound terms (retains compound and constituent sub-tokens)
    - Alphanumeric codes and measurements (e.g. '0.2%', '2016')
    """
    if not text:
        return []

    raw_tokens = TOKEN_PATTERN.findall(text.lower())
    tokens: list[str] = []

    for token in raw_tokens:
        clean = token.strip("-_")
        if not clean:
            continue

        if remove_stopwords and clean in DEFAULT_STOPWORDS:
            continue

        tokens.append(clean)

        # For hyphenated or underscored terms, also include constituent parts
        # so queries like 'blight' match 'early-blight'
        if "-" in clean or "_" in clean:
            subparts = re.split(r"[-_]+", clean)
            for part in subparts:
                if len(part) > 1 and (not remove_stopwords or part not in DEFAULT_STOPWORDS):
                    if part not in tokens:
                        tokens.append(part)

    return tokens
