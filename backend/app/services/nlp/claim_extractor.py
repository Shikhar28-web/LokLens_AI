"""
Claim Extractor module.
Extracts factual claims using an LLM, falling back to deterministic extraction.

v2 improvements:
- Multilingual (Devanagari) claim detection via script detection
- Improved short-claim and question filtering with configurable MIN_WORDS
- Better handling of compound sentences (sub-claim splitting)
- Deduplication of extracted claims before returning
- Graceful Unicode handling for Hindi/mixed text
"""

from typing import List, Dict, Any
from app.services.nlp.ner import get_spacy_model
from app.services.nlp.llm_client import call_llm_json
import logging
import re
import unicodedata

logger = logging.getLogger(__name__)

# Minimum meaningful word count for a claim
_MIN_WORDS = 4

# Devanagari detection: a string is considered Hindi/multilingual if
# it contains at least one Devanagari codepoint
_DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')

# UI labels / noise fragments to discard
_UI_LABELS_RE = re.compile(
    r'^(TOP STORIES|BREAKING NEWS|UPDATE|LIVE|VIEWS|REPLY|SHARE|LIKE'
    r'|SUBSCRIBE|FOLLOW|COMMENT|TRENDING|ADVERTISEMENT|SPONSORED'
    r'|READ MORE|SEE MORE|LOAD MORE|SHOW MORE)$',
    re.IGNORECASE
)

# Compound-sentence split delimiters (non-destructive – keep both sides)
_COMPOUND_SPLIT_RE = re.compile(
    r'(?:,\s*and\s+(?!therefore|because|so|thus|hence)|,\s*but\s+|'
    r',\s*while\s+|,\s*which\s+|;\s*)',
    re.IGNORECASE
)


def _is_devanagari_text(text: str) -> bool:
    """Return True if the text contains Devanagari (Hindi/Marathi etc.) characters."""
    return bool(_DEVANAGARI_RE.search(text))


def _dedup_claims(claims: List[str]) -> List[str]:
    """Remove exact duplicates and near-duplicates (stripped, lowercased)."""
    seen: set = set()
    result: List[str] = []
    for c in claims:
        norm = c.strip().lower()
        if norm and norm not in seen:
            seen.add(norm)
            result.append(c.strip())
    return result


def extract_structured_claims_llm(text: str) -> List[Dict[str, Any]]:
    """Uses a single LLM call to extract atomic claims and their search queries.

    Falls back to an empty list; callers should use extract_claims() as fallback.
    """
    if not text or not text.strip():
        return []

    prompt = f"""
You are a fact-checking assistant. Process the following text.
1. Break the entire text down into small, individual sentences or logical parts. Every single sentence must be treated as a separate claim.
2. Extract the exact text for each part. Do not invent or reword.
3. Every search query MUST strictly be the extracted sentence itself or a direct substring of it. DO NOT append ANY external words, metadata, or context.
4. Do NOT include OCR garbage, UI labels, or navigation elements.
5. If the text is in Hindi or a mix of Hindi and English, preserve the original language exactly.

Text:
{text}

Output JSON format exactly:
{{
  "claims": [
    {{
      "claim_text": "First small sentence exactly as it appears.",
      "entities": ["entity1", "entity2"],
      "numbers": ["150", "60"],
      "search_queries": ["exact claim substring"]
    }},
    {{
      "claim_text": "Second small sentence exactly as it appears.",
      "entities": ["entity3"],
      "numbers": [],
      "search_queries": ["exact claim substring"]
    }}
  ]
}}
"""
    try:
        result = call_llm_json(prompt)
        if result:
            raw_claims = result.get("claims", [])
            # Filter out garbage entries
            return [
                c for c in raw_claims
                if isinstance(c, dict)
                and c.get("claim_text", "").strip()
                and len(c["claim_text"].split()) >= _MIN_WORDS
            ]
    except Exception as e:
        logger.debug("LLM claim extraction failed: %s", e)

    return []


def extract_claims(text: str) -> List[str]:
    """
    Fallback deterministic claim extractor if LLM fails/is unavailable.

    Handles:
    - Standard English sentences
    - Devanagari / Hindi text (passed through without spaCy NLP which doesn't support it well)
    - Mixed-language text
    - Compound sentences split at coordinating conjunctions
    """
    if not text or not text.strip():
        return []

    nlp = get_spacy_model()
    doc = nlp(text)
    claims: List[str] = []

    for sent in doc.sents:
        sent_text = sent.text.strip()

        # Basic filters
        if not sent_text:
            continue
        if sent_text.endswith("?"):
            continue  # skip questions
        if _UI_LABELS_RE.match(sent_text):
            continue  # skip UI noise
        word_count = len(sent_text.split())
        if word_count < _MIN_WORDS:
            continue

        # For Devanagari sentences, skip spaCy POS since en_core_web_sm won't
        # understand them — accept the full sentence as one claim
        if _is_devanagari_text(sent_text):
            claims.append(sent_text)
            continue

        # Split compound English sentences at connectives
        atomic_parts = _COMPOUND_SPLIT_RE.split(sent_text)
        for part in atomic_parts:
            part = part.strip()
            if len(part.split()) < _MIN_WORDS:
                continue
            part_doc = nlp(part)
            has_verb = any(t.pos_ == "VERB" for t in part_doc)
            has_nsubj = any(
                t.dep_ in ("nsubj", "nsubjpass", "csubj", "csubjpass")
                for t in part_doc
            )
            if has_verb or has_nsubj:
                claims.append(part)

    # Fallback: treat entire text as one claim when nothing was extracted
    if not claims:
        stripped = text.strip()
        if len(stripped.split()) >= _MIN_WORDS and not stripped.endswith("?"):
            claims.append(stripped)

    return _dedup_claims(claims)
