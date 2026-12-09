"""
Query Generator module.
Generates multi-perspective search engine queries from a claim and its entities,
including direct factual searches, fact-check targeted searches, official verifications,
domain-specific queries, and social media scoped searches (X, Instagram, Reddit).

v2 improvements:
- Domain-specific query templates (political, scientific, historical, sports, financial)
- Devanagari / multilingual keyword passthrough
- Max query length guard (keeps queries ≤ 90 chars to avoid dilution)
- Query deduplication uses normalised tokens, not full string
- Cap raised to 7 queries for broader coverage
"""

import re
from typing import Dict, List, Any


# ── Domain detection cue-lists ─────────────────────────────────────────────────
_DOMAIN_CUES = {
    "political": [
        "election", "vote", "government", "parliament", "minister", "president",
        "prime minister", "senate", "congress", "democrat", "republican",
        "modi", "bjp", "congress party", "lok sabha", "rajya sabha", "policy",
    ],
    "scientific": [
        "nasa", "isro", "scientist", "research", "study", "vaccine", "covid",
        "climate", "satellite", "moon", "mars", "planet", "discovery", "experiment",
        "genome", "ai model", "artificial intelligence",
    ],
    "historical": [
        "war", "1947", "1971", "independence", "partition", "battle", "century",
        "colonial", "ancient", "emperor", "dynasty", "treaty", "revolution",
    ],
    "sports": [
        "ipl", "cricket", "football", "fifa", "olympic", "championship", "gold medal",
        "world cup", "tournament", "player", "match", "score", "wicket",
    ],
    "financial": [
        "stock", "market", "rupee", "₹", "rbi", "sebi", "bank", "loan", "interest",
        "inflation", "gdp", "economy", "budget", "tax", "nifty", "sensex",
    ],
}


def _detect_domain(text: str) -> str:
    """Return best-matching domain label or 'general'."""
    t = text.lower()
    scores = {d: sum(1 for cue in cues if cue in t) for d, cues in _DOMAIN_CUES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


def _trim(query: str, max_len: int = 90) -> str:
    """Trim query to max_len characters without cutting mid-word or leaving trailing OR/AND."""
    if len(query) > max_len:
        query = query[:max_len].rsplit(" ", 1)[0]
    query = re.sub(r'(\s+(?:OR|AND))+$', '', query.strip(), flags=re.IGNORECASE)
    return query.strip()


def generate_queries(claim_text: str, entities: Dict[str, List[str]] = None, global_context: str = "") -> List[str]:
    """
    Generate diverse, deduped search queries for a given claim.

    Strategy (in order of priority):
    1. Exact quoted phrase (if claim is 4-7 words)
    2. Meaningful keyword core (spaCy stopword-stripped)
    3. Entity-focused query (persons + orgs + location)
    4. Fact-check targeted query (generic)
    5. Domain-specific authoritative query
    6. Indian fact-checker / PIB query (when Indian context detected)
    7. Social media scoped query (X/Twitter)
    8. Temporal query (when a year is mentioned)

    Returns up to 7 deduplicated queries, each ≤ 90 characters.
    """
    if not claim_text or not claim_text.strip():
        return []

    entities = entities or {}
    queries: List[str] = []

    clean_text = claim_text.strip()
    words = clean_text.split()
    domain = _detect_domain(clean_text)

    # ── 1. Exact quoted phrase ────────────────────────────────────────────────
    if 4 <= len(words) <= 7:
        # Allow Devanagari too (not just ASCII-word chars)
        if not re.search(r'[^\w\s\u0900-\u097F,.\'-]', clean_text):
            queries.append(f'"{_trim(clean_text)}"')

    # ── 2. Meaningful keyword core (spaCy) ───────────────────────────────────
    try:
        from app.services.nlp.ner import get_spacy_model
        nlp = get_spacy_model()
        doc = nlp(clean_text)
        meaningful_words = [
            t.text for t in doc
            if not t.is_stop and not t.is_punct and not t.is_space and len(t.text) > 1
        ]
    except Exception:
        meaningful_words = []

    if not meaningful_words:
        meaningful_words = [w for w in words if len(w) > 3]

    reduced_core = _trim(" ".join(meaningful_words[:8]))
    if reduced_core:
        queries.append(reduced_core)

    # Fallback core (fewer words) used in later templates
    core_kw = _trim(" ".join(meaningful_words[:5])) if meaningful_words else _trim(" ".join(words[:4]))

    # ── 3. Entity-focused query ───────────────────────────────────────────────
    orgs_or_persons = (entities.get("orgs", []) + entities.get("persons", []))[:2]
    locations = entities.get("locations", [])[:1]
    concepts = entities.get("concepts", [])[:1]
    entity_parts = orgs_or_persons + locations + concepts
    if entity_parts:
        ent_query = _trim(" ".join(entity_parts))
        queries.append(ent_query)

    # ── 4. Generic fact-check query ───────────────────────────────────────────
    if core_kw:
        queries.append(_trim(f"{core_kw} fact check"))

    # ── 5. Domain-specific authoritative query ───────────────────────────────
    domain_suffix = {
        "political": "official statement government",
        "scientific": "research study official",
        "historical": "historical record verified",
        "sports": "official result stats",
        "financial": "official data RBI SEBI",
    }
    if domain in domain_suffix and core_kw:
        queries.append(_trim(f"{core_kw} {domain_suffix[domain]}"))

    # ── 6. Indian / PIB fact-checker query ───────────────────────────────────
    _INDIAN_CUES = {
        "india", "rbi", "rupee", "₹", "modi", "government", "ministry",
        "pib", "diwali", "yojana", "delhi", "india", "lok sabha", "rajya sabha",
        "isro", "niti aayog", "sebi", "supreme court",
    }
    if any(cue in clean_text.lower() for cue in _INDIAN_CUES) and core_kw:
        queries.append(_trim(f"{core_kw} PIB fact check site:pib.gov.in OR site:altnews.in OR site:boomlive.in"))

    # ── 7. Social media / X query ─────────────────────────────────────────────
    if core_kw:
        queries.append(_trim(f"(site:x.com OR site:twitter.com) {core_kw}"))

    # ── 8. Temporal query (year detected) ────────────────────────────────────
    year_match = re.search(r'\b(19\d\d|20[0-3]\d)\b', clean_text)
    if year_match and core_kw:
        queries.append(_trim(f"{core_kw} {year_match.group(1)}"))

    # ── Deduplication (token-set based, order-preserving) ────────────────────
    final_queries: List[str] = []
    seen_token_sets: List[frozenset] = []
    for q in queries:
        q = q.strip()
        if not q:
            continue
        tok_set = frozenset(re.findall(r"[\w\u0900-\u097F]+", q.lower()))
        # Accept if token set is not a subset of any already-accepted query
        if not any(tok_set <= s for s in seen_token_sets):
            seen_token_sets.append(tok_set)
            final_queries.append(q)

    return final_queries[:7]

