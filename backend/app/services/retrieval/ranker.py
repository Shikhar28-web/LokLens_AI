"""
Ranker
Combines TF-IDF, BM25, and semantic/entity overlap, filters low-relevance sentences,
weights by source authority, deduplicates them, and ranks the final top pieces of evidence.
"""

import logging
import re
from app.services.retrieval.tfidf_retriever import retrieve_top_sentences_tfidf
from app.services.retrieval.bm25_retriever import retrieve_top_sentences_bm25

logger = logging.getLogger(__name__)

_RANKER_STOPWORDS = {
    "about", "after", "again", "against", "almost", "also", "although", "always",
    "among", "another", "around", "because", "before", "being", "between", "both",
    "could", "during", "each", "either", "every", "first", "from", "further",
    "have", "having", "here", "herself", "himself", "however", "into", "itself",
    "just", "more", "most", "much", "must", "neither", "never", "only", "other",
    "ought", "ourselves", "over", "really", "same", "should", "since", "some",
    "such", "than", "that", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "under", "until",
    "very", "were", "what", "when", "where", "which", "while", "whom", "whose",
    "will", "with", "within", "without", "would", "your", "yours",
}


def _content_tokens(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[\w\u0900-\u097F]+", text.lower())
        if len(w) > 2 and w not in _RANKER_STOPWORDS
    }


def rank_and_extract_evidence(
    claim: str,
    document_text: str,
    top_n: int = 5,
    authority_score: float = 0.5,
    min_relevance: float = 0.15,
) -> list[dict]:
    """
    Runs TF-IDF and BM25 to extract relevant sentences, normalizes scores,
    adds semantic token-overlap and source-authority weighting, filters out
    unrelated sentences below `min_relevance`, and returns the top_n sentences.
    """
    if not claim or not document_text:
        return []

    candidate_n = max(top_n * 2, 6)
    tfidf_results = retrieve_top_sentences_tfidf(claim, document_text, top_n=candidate_n)
    bm25_results = retrieve_top_sentences_bm25(claim, document_text, top_n=candidate_n)

    max_bm25 = max((res["score"] for res in bm25_results), default=0.0)
    claim_tokens = _content_tokens(claim)

    evidence_dict = {}

    for res in tfidf_results:
        sent = res["sentence"]
        evidence_dict[sent] = {
            "sentence": sent,
            "tfidf_score": float(res["score"]),
            "bm25_score": 0.0,
            "bm25_norm": 0.0,
        }

    for res in bm25_results:
        sent = res["sentence"]
        norm_b = (float(res["score"]) / max_bm25) if max_bm25 > 0 else 0.0
        if sent in evidence_dict:
            evidence_dict[sent]["bm25_score"] = float(res["score"])
            evidence_dict[sent]["bm25_norm"] = norm_b
        else:
            evidence_dict[sent] = {
                "sentence": sent,
                "tfidf_score": 0.0,
                "bm25_score": float(res["score"]),
                "bm25_norm": norm_b,
            }

    clamped_auth = max(0.0, min(1.0, float(authority_score)))
    authority_factor = 0.75 + 0.25 * clamped_auth

    ranked_evidence = []
    filtered_count = 0
    for item in evidence_dict.values():
        sent_tokens = _content_tokens(item["sentence"])
        overlap_ratio = (
            len(claim_tokens & sent_tokens) / len(claim_tokens)
            if claim_tokens else 0.0
        )
        semantic_score = (
            0.35 * item["tfidf_score"]
            + 0.35 * item["bm25_norm"]
            + 0.30 * overlap_ratio
        )
        combined = round(semantic_score * authority_factor, 4)
        if combined < min_relevance:
            filtered_count += 1
            continue
        item["overlap_score"] = round(overlap_ratio, 4)
        item["authority_factor"] = round(authority_factor, 4)
        item["combined_score"] = combined
        ranked_evidence.append(item)

    if filtered_count:
        logger.debug(
            "Filtered %d low-relevance sentences (< %.2f) for claim: %s",
            filtered_count, min_relevance, claim[:80],
        )

    ranked_evidence.sort(key=lambda x: x["combined_score"], reverse=True)
    return ranked_evidence[:top_n]
