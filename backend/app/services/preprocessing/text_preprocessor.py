"""
Text preprocessing module.
Handles unicode normalization, whitespace stripping, and basic cleaning
before passing text to the NLP pipeline.

v2 improvements:
- Devanagari script preservation through all regex passes
- Social-media artifact handling (hashtags stripped of #, @-mentions neutralized)
- Better OCR noise line filter that handles mixed-script lines
- LLM OCR correction applied only when text is > 20 chars (avoids wasting tokens)
"""

import re
import unicodedata


# ── Contraction maps ──────────────────────────────────────────────────────────
_ENGLISH_CONTRACTIONS = {
    r"\bdon't\b": "do not", r"\bdoesn't\b": "does not", r"\bdidn't\b": "did not",
    r"\bcan't\b": "cannot", r"\bwon't\b": "will not", r"\bisn't\b": "is not",
    r"\baren't\b": "are not", r"\bwasn't\b": "was not", r"\bweren't\b": "were not",
    r"\bhaven't\b": "have not", r"\bhasn't\b": "has not", r"\bhadn't\b": "had not",
    r"\bi'm\b": "i am", r"\byou're\b": "you are", r"\bhe's\b": "he is",
    r"\bshe's\b": "she is", r"\bit's\b": "it is", r"\bwe're\b": "we are",
    r"\bthey're\b": "they are", r"\bthat's\b": "that is",
    r"\bcouldn't\b": "could not", r"\bshouldn't\b": "should not",
    r"\bwouldn't\b": "would not",
}

# Devanagari range
_DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')


def _has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def normalize_text(text: str) -> str:
    """
    Normalize text for NLP processing based on comprehensive NLP checklist.
    - NFKC Unicode normalization
    - Strip excessive whitespace, tabs, newlines
    - Remove HTML tags, URLs, email IDs
    - Remove irrelevant emojis and special symbols
    - Normalize contractions ("don't" -> "do not")
    - Fix obvious duplicate characters (e.g., 'aaa' -> 'aa')
    - PRESERVES: Case (for NER), Punctuation, Stopwords, Numbers, Devanagari.

    New in v2:
    - Hashtag '#' prefix stripped; @-mentions replaced with '@USER'
    - Devanagari characters are never stripped by the emoji/symbol filter
    - LLM correction only fires when text length > 20 chars
    """
    if not text:
        return ""

    # 1. Unicode Normalization
    text = unicodedata.normalize("NFKC", text)

    # 2. Remove control characters and zero-width spaces
    text = re.sub(r'[\u200b\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)

    # 3. Remove HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # 4. Remove URLs and Email IDs
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\S+@\S+', ' ', text)

    # 5. Social-media artifacts
    # Strip '#' from hashtags but keep the word (e.g. #Modi → Modi)
    text = re.sub(r'#(\w+)', r'\1', text)
    # Neutralise @-mentions
    text = re.sub(r'@[\w]+', '@USER', text)

    # 6. Remove Emojis and obscure symbols — keep ASCII printable, Devanagari, common punct
    text = re.sub(
        r'[^\w\s.,!?;:\'"()\[\]{}&\#%*+\-=/\u0900-\u097F\u0966-\u096F₹$€£<>]',
        '',
        text,
    )

    # 7. Normalize contractions
    for pattern, replacement in _ENGLISH_CONTRACTIONS.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # 8. Remove duplicate characters for letters (3 or more reduced to 2)
    text = re.sub(r'([a-zA-Z])\1{2,}', r'\1\1', text)

    # 9. Filter OCR garbage line-by-line to preserve linebreaks
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        words = line.split(' ')
        cleaned_words = []
        for w in words:
            if not w:
                continue
            # Keep Devanagari words unconditionally
            if _has_devanagari(w):
                cleaned_words.append(w)
                continue
            # Strip isolated punctuation chunks (e.g. "/", ",.", "=", "\\")
            if all(not c.isalnum() for c in w) and w not in ('%', '$', '₹', '€', '£', '+', '-', '...', '..'):
                continue
            # Strip strange single characters (e.g. "m", "g", "j") - keep valid ones
            if len(w) == 1 and w.isalpha() and w.lower() not in ('a', 'i'):
                continue
            # Strip weird purely numeric-symbol mashups
            if len(w) > 3 and not any(c.isalpha() or c.isdigit() for c in w):
                continue
            cleaned_words.append(w)
        cleaned_lines.append(" ".join(cleaned_words))

    text = "\n".join(cleaned_lines)

    # 10. Handle literal \n strings (escaped newline sequences in JSON/strings)
    text = text.replace('\\n', '\n')

    # 11. Collapse 3+ consecutive newlines to double newline (preserve paragraph breaks),
    #     then collapse multiple spaces on a single line, then strip.
    text = re.sub(r'\r\n', '\n', text)          # normalize Windows line endings
    text = re.sub(r'\n{3,}', '\n\n', text)      # preserve paragraph structure (≤2 newlines)
    text = re.sub(r'[ \t]+', ' ', text)         # collapse horizontal whitespace only
    text = re.sub(r'\n ', '\n', text)           # remove leading spaces after newline
    text = text.strip()

    # 12. Context-aware OCR Spelling Correction (LLM) — only for sufficiently long text
    if len(text) > 20:
        try:
            from app.services.nlp.llm_client import call_llm_json
            prompt = f"""
You are an expert OCR text corrector.
Read the following text. If any word is clearly an OCR error, hallucination, or misspelled word not in the English dictionary, fix it based on the meaning of the sentence.
Do NOT rewrite the sentence structure, do NOT change valid words, and do NOT add new information. Just fix the gibberish words contextually.
Preserve any Hindi/Devanagari text exactly as-is.

Text: {text}

Output JSON format exactly:
{{
    "corrected_text": "The fixed string"
}}
"""
            res = call_llm_json(prompt)
            if res and "corrected_text" in res:
                cand = str(res["corrected_text"]).strip()
                bad_phrases = ("incomplete extraction", "please provide", "cannot correct", "as an ai")
                if cand and not any(bp in cand.lower() for bp in bad_phrases):
                    text = cand
        except Exception:
            pass

    return text
