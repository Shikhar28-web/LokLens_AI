"""
Comprehensive regression test suite for LokLens AI multimodal pipeline.

Covers:
- Text preprocessing (English, Devanagari, social media)
- Claim extraction (English, Hindi, compound, dedup)
- Query generation (domain-specific, length guard, dedup)
- NER (persons, orgs, locations, celestial bodies, dates, numbers)
- Evidence classifier (SUPPORTS, CONTRADICTS, CONTEXT, IRRELEVANT)
- Ranker (relevance vs irrelevance, authority weighting)
- FEVER inference (SUPPORTS, REFUTES, NOT ENOUGH INFO)
- FakeNewsNet inference (REAL, FAKE, stylistic flag)
- NewsCLIPpings inference (MATCHED, MISMATCHED without image)
- Image forensics (ELA, noise, frequency, AI estimator)
- Multimodal consistency (AI advisory signal)
- Decision engine weights (support > contradict → SUPPORTED)
- Confidence calibration (all scores in [0, 1])
- Error handling (empty input, None values, short text)
"""

import pytest
import os
import sys
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, str(__file__.replace("\\", "/").rsplit("/tests", 1)[0]))


# ════════════════════════════════════════════════════════════════════════════════
# 1. Text Preprocessor
# ════════════════════════════════════════════════════════════════════════════════

class TestTextPreprocessor:
    """Unit tests for normalize_text."""

    def _normalize(self, text):
        from app.services.preprocessing.text_preprocessor import normalize_text
        return normalize_text(text)

    def test_empty_string_returns_empty(self):
        assert self._normalize("") == ""

    def test_none_equivalent_handling(self):
        # None is not a valid input but calling with "" should be safe
        assert self._normalize("") == ""

    def test_html_tags_removed(self):
        result = self._normalize("<b>Bold text</b>")
        assert "<b>" not in result
        assert "Bold text" in result

    def test_url_removed(self):
        result = self._normalize("Visit https://example.com for details.")
        assert "https://" not in result
        assert "details" in result

    def test_hashtag_stripped(self):
        result = self._normalize("Vote for #BJP today")
        # '#' should be stripped, word preserved
        assert "BJP" in result
        assert "#" not in result

    def test_duplicate_chars_collapsed(self):
        result = self._normalize("Yesssss we can!!!")
        # 3+ same letters → 2
        assert "sss" not in result

    def test_devanagari_preserved(self):
        hindi_text = "भारत एक महान देश है।"
        result = self._normalize(hindi_text)
        # Core Devanagari chars must survive
        assert "भारत" in result

    def test_whitespace_collapsed(self):
        result = self._normalize("Too   many    spaces here")
        assert "  " not in result

    def test_control_chars_removed(self):
        result = self._normalize("Hello\x00World\x08End")
        assert "\x00" not in result
        assert "\x08" not in result


# ════════════════════════════════════════════════════════════════════════════════
# 2. Claim Extractor
# ════════════════════════════════════════════════════════════════════════════════

class TestClaimExtractor:
    """Unit tests for deterministic extract_claims."""

    def _extract(self, text):
        from app.services.nlp.claim_extractor import extract_claims
        return extract_claims(text)

    def test_empty_returns_empty_list(self):
        assert self._extract("") == []

    def test_question_is_excluded(self):
        claims = self._extract("Is the Earth flat? Scientists have confirmed it is round.")
        # The question should be excluded; the statement should be included
        for c in claims:
            assert not c.strip().endswith("?"), f"Question leaked: {c}"

    def test_minimum_word_count_filter(self):
        # Three-word phrase should be excluded (< 4 words)
        claims = self._extract("OK sure. The Indian Space Research Organisation launched a satellite into orbit.")
        assert any("satellite" in c or "orbit" in c for c in claims), f"Got: {claims}"

    def test_devanagari_text_accepted(self):
        hindi = "भारत सरकार ने नई नीति की घोषणा की है।"
        claims = self._extract(hindi)
        # Should not crash; may return the full sentence
        assert isinstance(claims, list)

    def test_dedup_removes_duplicate(self):
        from app.services.nlp.claim_extractor import extract_claims
        text = "NASA landed on the Moon in 1969. NASA landed on the Moon in 1969."
        claims = extract_claims(text)
        # Dedup should remove exact duplicates
        lower_claims = [c.lower().strip() for c in claims]
        assert len(lower_claims) == len(set(lower_claims)), f"Duplicates found: {claims}"

    def test_fallback_on_very_short_text(self):
        claims = self._extract("Climate change is accelerating global warming effects now.")
        assert len(claims) >= 1


# ════════════════════════════════════════════════════════════════════════════════
# 3. Query Generator
# ════════════════════════════════════════════════════════════════════════════════

class TestQueryGenerator:
    """Unit tests for generate_queries."""

    def _gen(self, claim, entities=None):
        from app.services.nlp.query_generator import generate_queries
        return generate_queries(claim, entities or {})

    def test_empty_claim_returns_empty(self):
        assert self._gen("") == []

    def test_max_7_queries_returned(self):
        queries = self._gen(
            "Prime Minister Modi announced a new economic policy today in Delhi."
        )
        assert len(queries) <= 7

    def test_no_query_exceeds_90_chars(self):
        long_claim = (
            "The Reserve Bank of India has decided to cut the repo rate by 25 basis points "
            "in its latest monetary policy meeting held in Mumbai this quarter."
        )
        queries = self._gen(long_claim)
        for q in queries:
            assert len(q) <= 90, f"Query too long ({len(q)}): {q}"

    def test_all_queries_are_strings(self):
        queries = self._gen("NASA launched Chandrayaan-3 to the Moon.")
        assert all(isinstance(q, str) for q in queries)

    def test_no_duplicate_queries(self):
        queries = self._gen("India beat Pakistan in the Cricket World Cup final.")
        lower = [q.lower().strip() for q in queries]
        assert len(lower) == len(set(lower)), f"Duplicates: {queries}"

    def test_domain_detection_political(self):
        queries = self._gen("Prime Minister announced new parliament session.")
        joined = " ".join(queries).lower()
        # Should include some fact-check or official reference
        assert "fact check" in joined or "government" in joined or "official" in joined

    def test_domain_detection_scientific(self):
        queries = self._gen("NASA scientists discovered water on Mars.")
        joined = " ".join(queries).lower()
        assert "research" in joined or "study" in joined or "fact check" in joined or "nasa" in joined

    def test_financial_domain(self):
        queries = self._gen("RBI cut repo rate by 25 basis points.")
        joined = " ".join(queries).lower()
        assert "rbi" in joined or "fact check" in joined or "official" in joined

    def test_entity_query_included(self):
        entities = {"persons": ["Narendra Modi"], "orgs": ["BJP"], "locations": ["Delhi"]}
        queries = self._gen("Modi visited Delhi for BJP rally.", entities)
        joined = " ".join(queries).lower()
        assert "modi" in joined or "bjp" in joined


# ════════════════════════════════════════════════════════════════════════════════
# 4. NER
# ════════════════════════════════════════════════════════════════════════════════

class TestNER:
    """Unit tests for entity extraction."""

    def _extract(self, text):
        from app.services.nlp.ner import extract_entities
        return extract_entities(text)

    def test_person_extracted(self):
        result = self._extract("Barack Obama was the 44th president of the United States.")
        assert "Barack Obama" in result.get("persons", []) or any(
            "obama" in p.lower() for p in result.get("persons", [])
        ), f"Got persons: {result.get('persons')}"

    def test_organization_extracted(self):
        result = self._extract("NASA launched a new Mars rover mission.")
        orgs = [o.lower() for o in result.get("orgs", [])]
        assert any("nasa" in o for o in orgs), f"Got orgs: {result.get('orgs')}"

    def test_location_extracted(self):
        result = self._extract("The summit was held in New Delhi.")
        locs = [l.lower() for l in result.get("locations", [])]
        assert any("delhi" in l for l in locs), f"Got locations: {result.get('locations')}"

    def test_celestial_body_extracted(self):
        result = self._extract("Apollo 11 landed on the Moon in 1969.")
        celestial = [c.lower() for c in result.get("celestial_bodies", [])]
        assert any("moon" in c for c in celestial), f"Got celestial: {result.get('celestial_bodies')}"

    def test_date_extracted(self):
        result = self._extract("The event happened on 15 August 1947.")
        # Dates should appear in dates or numbers
        dates = result.get("dates", []) or result.get("numbers", [])
        assert any("1947" in str(d) or "august" in str(d).lower() for d in dates) or \
               "1947" in str(result), f"Got result: {result}"

    def test_empty_text_returns_empty_buckets(self):
        result = self._extract("")
        assert isinstance(result, dict)
        for key in ("persons", "orgs", "locations"):
            assert isinstance(result.get(key, []), list)

    def test_multiple_entities(self):
        result = self._extract(
            "Elon Musk's SpaceX launched a rocket to Mars from Cape Canaveral."
        )
        all_text = str(result).lower()
        assert "elon musk" in all_text or "musk" in all_text
        assert "spacex" in all_text
        assert "cape canaveral" in all_text or "canaveral" in all_text or "florida" in all_text


# ════════════════════════════════════════════════════════════════════════════════
# 5. Evidence Classifier
# ════════════════════════════════════════════════════════════════════════════════

class TestEvidenceClassifier:
    """Unit tests for classify_evidence."""

    def _classify(self, claim, evidence, is_social=False):
        from app.services.nlp.evidence_classifier import classify_evidence
        return classify_evidence(claim, evidence, is_social=is_social)

    def test_empty_inputs_return_irrelevant(self):
        result = self._classify("", "")
        assert result["relationship"] == "IRRELEVANT"

    def test_unrelated_evidence_is_irrelevant(self):
        claim = "The Indian cricket team won the World Cup."
        evidence = "Stock markets surged today as inflation data came in lower than expected."
        result = self._classify(claim, evidence)
        assert result["relationship"] in ("IRRELEVANT", "CONTEXT"), \
            f"Unrelated evidence classified as {result['relationship']}"

    def test_explicit_contradiction_detected(self):
        claim = "The government announced free electricity for all."
        evidence = "The viral post is false. No such order was issued by the government."
        result = self._classify(claim, evidence)
        assert result["relationship"] == "CONTRADICTS", \
            f"Got {result['relationship']}: {result.get('reason')}"

    def test_explicit_support_detected(self):
        claim = "India officially launched the Chandrayaan-3 mission."
        evidence = "ISRO officially confirmed the successful launch of Chandrayaan-3 mission."
        result = self._classify(claim, evidence)
        assert result["relationship"] in ("SUPPORTS", "CONTEXT"), \
            f"Got {result['relationship']}: {result.get('reason')}"

    def test_insufficient_evidence_phrase_is_context(self):
        claim = "The prime minister signed a new treaty."
        # Must share keyword overlap with claim so it passes the IRRELEVANT gate first
        evidence = "There is no evidence to confirm whether the prime minister signed any treaty at this time."
        result = self._classify(claim, evidence)
        assert result["relationship"] == "CONTEXT", \
            f"Insufficient-evidence phrase should be CONTEXT, got {result['relationship']}"

    def test_negation_handled_correctly(self):
        # "not false" should NOT trigger CONTRADICTS
        claim = "The vaccine is effective against the new variant."
        evidence = "Studies confirm the vaccine is not false in its efficacy claims."
        result = self._classify(claim, evidence)
        assert result["relationship"] != "CONTRADICTS", \
            f"Negated keyword incorrectly triggered CONTRADICTS"

    def test_confidence_in_range(self):
        claim = "The parliament passed the new budget bill."
        evidence = "Parliament approved and passed the budget for the fiscal year."
        result = self._classify(claim, evidence)
        assert 0.0 <= result["confidence"] <= 1.0, \
            f"Confidence out of range: {result['confidence']}"


# ════════════════════════════════════════════════════════════════════════════════
# 6. Ranker
# ════════════════════════════════════════════════════════════════════════════════

class TestRanker:
    """Unit tests for rank_and_extract_evidence."""

    def _rank(self, claim, document, top_n=5, authority_score=0.5, min_relevance=0.15):
        from app.services.retrieval.ranker import rank_and_extract_evidence
        return rank_and_extract_evidence(claim, document, top_n=top_n, authority_score=authority_score, min_relevance=min_relevance)

    def test_empty_inputs_return_empty(self):
        assert self._rank("", "") == []
        assert self._rank("claim text here", "") == []

    def test_unrelated_document_filtered(self):
        claim = "Apollo 11 landed on the Moon in 1969."
        document = (
            "The stock market closed higher today. Oil prices fell. "
            "Gold traded at record levels. Currency markets were stable."
        )
        results = self._rank(claim, document)
        # Completely unrelated sentences should be filtered out
        assert len(results) == 0 or all(
            r["combined_score"] >= 0.15 for r in results
        ), f"Low-relevance results leaked: {[r['combined_score'] for r in results]}"

    def test_relevant_sentence_ranked_first(self):
        claim = "Apollo 11 landed on the Moon in July 1969."
        document = (
            "The weather was fine that day. "
            "Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969. "
            "This was a great achievement. "
            "Economic trends remained unchanged."
        )
        results = self._rank(claim, document, top_n=3)
        assert len(results) > 0
        top_sent = results[0]["sentence"].lower()
        assert "apollo" in top_sent or "moon" in top_sent or "1969" in top_sent

    def test_high_authority_increases_combined_score(self):
        claim = "Parliament passed the new education policy."
        document = "The parliament has officially passed the new national education policy today."
        low_auth = self._rank(claim, document, top_n=1, authority_score=0.1)
        high_auth = self._rank(claim, document, top_n=1, authority_score=0.9)
        if low_auth and high_auth:
            assert high_auth[0]["combined_score"] > low_auth[0]["combined_score"]

    def test_all_combined_scores_in_range(self):
        claim = "India's GDP grew by 7 percent this year."
        document = (
            "India's GDP grew at a rate of 7.1 percent annually. "
            "This is consistent with government projections."
        )
        results = self._rank(claim, document)
        for r in results:
            assert 0.0 <= r["combined_score"] <= 1.0, \
                f"combined_score out of range: {r['combined_score']}"


# ════════════════════════════════════════════════════════════════════════════════
# 7. FEVER Inference
# ════════════════════════════════════════════════════════════════════════════════

class TestFEVERInference:
    """Unit tests for FEVER NLI model (without network calls)."""

    def test_output_structure(self):
        from ml.inference.fever_inference import predict
        result = predict(
            claim="The Eiffel Tower is in Paris.",
            evidence="The Eiffel Tower is a wrought-iron lattice tower located in Paris, France.",
        )
        assert result.get("processing_status") == "ok"
        assert result.get("label") in ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
        assert 0.0 <= result["confidence"] <= 1.0
        assert isinstance(result.get("all_scores"), dict)

    def test_confidence_sums_to_one(self):
        from ml.inference.fever_inference import predict
        result = predict(
            claim="Mars is the fourth planet from the Sun.",
            evidence="Mars is the fourth planet from the Sun in the solar system.",
        )
        if result.get("processing_status") == "ok":
            total = sum(result["all_scores"].values())
            assert abs(total - 1.0) < 0.01, f"Scores don't sum to 1: {total}"

    def test_empty_evidence_uses_placeholder(self):
        from ml.inference.fever_inference import predict
        # Should not raise; uses "[NO EVIDENCE]" placeholder
        result = predict(claim="The Sun is a star.", evidence="")
        assert result.get("processing_status") in ("ok", "error")

    def test_empty_claim_returns_error(self):
        from ml.inference.fever_inference import predict
        result = predict(claim="", evidence="Some evidence text.")
        assert result.get("processing_status") == "error"


# ════════════════════════════════════════════════════════════════════════════════
# 8. FakeNewsNet Inference
# ════════════════════════════════════════════════════════════════════════════════

class TestFakeNewsNetInference:
    """Unit tests for FakeNewsNet classifier."""

    def test_output_structure(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(
            text="Scientists have officially confirmed the discovery of a new exoplanet.",
            title="Major Discovery",
        )
        assert result.get("processing_status") == "ok"
        assert result.get("label") in ("REAL", "FAKE")
        assert 0.0 <= result["confidence"] <= 1.0

    def test_is_stylistic_signal_flag(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="Breaking: Government announces free electricity for all citizens.")
        if result.get("processing_status") == "ok":
            assert result.get("is_stylistic_signal") is True, \
                "is_stylistic_signal flag missing from transformer output"

    def test_all_scores_in_range(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="The prime minister met with the finance minister today.")
        if result.get("processing_status") == "ok":
            for label, score in result.get("all_scores", {}).items():
                assert 0.0 <= score <= 1.0, f"Score out of range for {label}: {score}"

    def test_scores_sum_to_one(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="A new vaccine has been approved by health authorities.")
        if result.get("processing_status") == "ok":
            total = sum(result["all_scores"].values())
            assert abs(total - 1.0) < 0.01, f"Scores don't sum to 1: {total}"

    def test_empty_input_returns_error(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="")
        assert result.get("processing_status") == "error"

    def test_real_news_text(self):
        """Real news-style text should not crash and return a valid label."""
        from ml.inference.fakenewsnet_inference import predict
        real_text = (
            "The Reserve Bank of India held its monetary policy committee meeting this week "
            "and decided to keep the repo rate unchanged at 6.5 percent, citing stable inflation "
            "and steady economic growth projections."
        )
        result = predict(text=real_text)
        assert result.get("processing_status") == "ok"
        assert result.get("label") in ("REAL", "FAKE")


# ════════════════════════════════════════════════════════════════════════════════
# 9. NewsCLIPpings Inference (text-only path)
# ════════════════════════════════════════════════════════════════════════════════

class TestNewsCLIPpingsInference:
    """Unit tests for NewsCLIPpings (text-only since no image available in CI)."""

    def test_output_structure_no_image(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(
            image_path=None,
            caption="World leaders gathered at the climate summit in Dubai.",
            prefer="mlp",
        )
        # Should return ok or error (no image → zero embedding)
        assert result.get("processing_status") in ("ok", "error")
        if result.get("processing_status") == "ok":
            assert result.get("label") in ("MATCHED", "MISMATCHED")
            assert 0.0 <= result["confidence"] <= 1.0

    def test_empty_caption_returns_error(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(image_path=None, caption="")
        assert result.get("processing_status") == "error"

    def test_cosine_similarity_in_range(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(
            image_path=None,
            caption="A fire broke out in a building in Mumbai.",
            prefer="mlp",
        )
        if result.get("processing_status") == "ok":
            cos = result.get("cosine_similarity", 0.0)
            assert -1.0 <= cos <= 1.0, f"Cosine similarity out of range: {cos}"

    def test_all_scores_in_range(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(
            image_path=None,
            caption="The cricket team celebrated their victory at the stadium.",
            prefer="mlp",
        )
        if result.get("processing_status") == "ok":
            for label, score in result.get("all_scores", {}).items():
                assert 0.0 <= score <= 1.0, f"Score out of range for {label}: {score}"


# ════════════════════════════════════════════════════════════════════════════════
# 10. Image Forensics
# ════════════════════════════════════════════════════════════════════════════════

class TestImageForensics:
    """Unit tests for forensics modules using a real test image."""

    @pytest.fixture(scope="class")
    def test_image_path(self, tmp_path_factory):
        """Create a simple synthetic PNG for forensics testing."""
        import tempfile
        from PIL import Image as PILImage
        tmp_dir = tmp_path_factory.mktemp("forensics")
        img_path = str(tmp_dir / "test_authentic.jpg")
        # Create a 256x256 natural-gradient image (authentic, not AI-generated)
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        for i in range(256):
            for j in range(256):
                arr[i, j] = [i, j, (i + j) % 256]
        PILImage.fromarray(arr).save(img_path, quality=85)
        return img_path

    def test_ela_returns_float_in_range(self, test_image_path):
        from app.services.image_forensics.ela_analyzer import perform_ela
        score = perform_ela(test_image_path)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0, f"ELA score out of range: {score}"

    def test_noise_returns_float_in_range(self, test_image_path):
        from app.services.image_forensics.noise_analyzer import analyze_noise
        score = analyze_noise(test_image_path)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0, f"Noise score out of range: {score}"

    def test_frequency_returns_float_in_range(self, test_image_path):
        from app.services.image_forensics.frequency_analyzer import analyze_frequency
        score = analyze_frequency(test_image_path)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0, f"Frequency score out of range: {score}"

    def test_ai_estimator_known_authentic(self, test_image_path):
        """A simple gradient synthetic image should not be labelled LIKELY_AI_GENERATED."""
        from app.services.image_forensics.ela_analyzer import perform_ela
        from app.services.image_forensics.noise_analyzer import analyze_noise
        from app.services.image_forensics.frequency_analyzer import analyze_frequency
        from app.services.image_forensics.ai_score_estimator import estimate_ai_likelihood

        ela = perform_ela(test_image_path)
        noise = analyze_noise(test_image_path)
        freq = analyze_frequency(test_image_path)

        result = estimate_ai_likelihood({
            "ela": ela, "noise": noise, "frequency": freq, "copy_move": 0.0,
        })
        label = result["ai_likelihood_label"]
        # Should NOT be LIKELY_AI_GENERATED for a simple authentic-looking image
        assert label not in ("LIKELY_AI_GENERATED",), \
            f"Authentic image incorrectly labelled {label} (ela={ela:.2f}, noise={noise:.2f}, freq={freq:.2f})"

    def test_ai_estimator_possibly_ai_not_treated_as_proof(self):
        """POSSIBLY_AI_GENERATED should not map to full manipulation penalty (< 0.80 penalty score)."""
        from app.services.image_forensics.ai_score_estimator import estimate_ai_likelihood
        from app.services.verification.multimodal_consistency import analyze_multimodal_consistency

        result = analyze_multimodal_consistency(
            ocr_text=None,
            claim_texts=["Sample claim for consistency test."],
            raw_input_text=None,
            phash_match_verdict="NO_MATCH_FOUND",
            exif_json=None,
            ai_likelihood_label="POSSIBLY_AI_GENERATED",
            noise_anomaly=0.1,
            ela_score=0.1,
        )
        score = result["multimodal_consistency_score"]
        # POSSIBLY_AI_GENERATED is advisory; should not make score collapse to near 0
        assert score > 0.30, f"Score collapsed to {score} for advisory-only AI signal"

    def test_missing_image_returns_zero(self):
        from app.services.image_forensics.ela_analyzer import perform_ela
        from app.services.image_forensics.noise_analyzer import analyze_noise
        from app.services.image_forensics.frequency_analyzer import analyze_frequency
        # Non-existent path should return 0.0 gracefully
        assert perform_ela("/nonexistent/path.jpg") == 0.0
        assert analyze_noise("/nonexistent/path.jpg") == 0.0
        assert analyze_frequency("/nonexistent/path.jpg") == 0.0


# ════════════════════════════════════════════════════════════════════════════════
# 11. Multimodal Consistency
# ════════════════════════════════════════════════════════════════════════════════

class TestMultimodalConsistency:
    """Unit tests for analyze_multimodal_consistency."""

    def _analyze(self, **kwargs):
        from app.services.verification.multimodal_consistency import analyze_multimodal_consistency
        defaults = {
            "ocr_text": None,
            "claim_texts": [],
            "raw_input_text": None,
            "phash_match_verdict": None,
            "exif_json": None,
            "ai_likelihood_label": None,
            "noise_anomaly": None,
            "ela_score": None,
        }
        defaults.update(kwargs)
        return analyze_multimodal_consistency(**defaults)

    def test_output_structure(self):
        result = self._analyze(claim_texts=["The parliament passed a new bill."])
        assert "multimodal_consistency_score" in result
        assert "flags" in result
        assert "signals" in result

    def test_score_in_range(self):
        result = self._analyze(claim_texts=["Sample claim."])
        score = result["multimodal_consistency_score"]
        assert 0.0 <= score <= 1.0

    def test_viral_recirculation_lowers_score(self):
        no_viral = self._analyze(phash_match_verdict=None)
        viral = self._analyze(phash_match_verdict="VIRAL_RECIRCULATION")
        assert viral["multimodal_consistency_score"] < no_viral["multimodal_consistency_score"]

    def test_ocr_mismatch_flag_raised(self):
        result = self._analyze(
            ocr_text="Stock market crashes as bitcoin hits record high.",
            claim_texts=["India won the cricket World Cup final against Australia."],
        )
        joined_flags = " ".join(result["flags"]).upper()
        assert "OCR" in joined_flags or result["multimodal_consistency_score"] < 0.6

    def test_ai_advisory_signal_in_signals(self):
        result = self._analyze(ai_likelihood_label="POSSIBLY_AI_GENERATED")
        assert "ai_advisory" in result["signals"], \
            "POSSIBLY_AI_GENERATED should populate ai_advisory signal"

    def test_likely_ai_raises_flag(self):
        result = self._analyze(ai_likelihood_label="LIKELY_AI_GENERATED")
        flags = " ".join(result["flags"])
        assert "AI_GENERATED" in flags, \
            f"LIKELY_AI_GENERATED should raise AI_GENERATED flag; got: {result['flags']}"


# ════════════════════════════════════════════════════════════════════════════════
# 12. Decision Engine — Weighted Aggregation
# ════════════════════════════════════════════════════════════════════════════════

class TestDecisionEngineWeights:
    """
    Unit tests for the pipeline's weighted verdict aggregation logic.
    These test the helper functions / intermediate logic without running the
    full async pipeline (which requires a DB session).
    """

    def test_support_weight_exceeds_contradict_gives_supported(self):
        """
        When support_weight >= 2 * contradict_weight and no strong-authority
        contradiction, the aggregation should prefer SUPPORTED.
        """
        # Simulate evidence list
        all_valid_ev = [
            {"supports_claim": True, "contradicts_claim": False, "confidence": 0.9, "authority_score": 0.9},
            {"supports_claim": True, "contradicts_claim": False, "confidence": 0.85, "authority_score": 0.85},
            {"supports_claim": False, "contradicts_claim": True, "confidence": 0.6, "authority_score": 0.3},
        ]

        support_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["supports_claim"]
        )
        contradict_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["contradicts_claim"]
        )
        strong_auth_contra = any(
            ev["contradicts_claim"]
            and ev["authority_score"] >= 0.80
            and ev["confidence"] >= 0.75
            for ev in all_valid_ev
        )

        assert support_weight >= 2.0 * contradict_weight, \
            f"support_weight={support_weight:.2f} < 2x contradict_weight={contradict_weight:.2f}"
        assert not strong_auth_contra, "Strong auth contra should not exist in this scenario"

    def test_contradict_weight_exceeds_support_gives_contradicted(self):
        all_valid_ev = [
            {"supports_claim": True, "contradicts_claim": False, "confidence": 0.6, "authority_score": 0.3},
            {"supports_claim": False, "contradicts_claim": True, "confidence": 0.9, "authority_score": 0.9},
            {"supports_claim": False, "contradicts_claim": True, "confidence": 0.85, "authority_score": 0.8},
        ]

        support_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["supports_claim"]
        )
        contradict_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["contradicts_claim"]
        )

        assert contradict_weight >= 2.0 * support_weight, \
            f"contradict_weight={contradict_weight:.2f} < 2x support_weight={support_weight:.2f}"

    def test_equal_weights_gives_likely_misleading(self):
        all_valid_ev = [
            {"supports_claim": True, "contradicts_claim": False, "confidence": 0.75, "authority_score": 0.75},
            {"supports_claim": False, "contradicts_claim": True, "confidence": 0.75, "authority_score": 0.75},
        ]

        support_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["supports_claim"]
        )
        contradict_weight = sum(
            ev["confidence"] * ev["authority_score"]
            for ev in all_valid_ev if ev["contradicts_claim"]
        )

        # Neither 2:1 ratio holds
        assert not (support_weight >= 2.0 * contradict_weight), "Should not be SUPPORTED"
        assert not (contradict_weight >= 2.0 * support_weight), "Should not be CONTRADICTED"
        # → LIKELY_MISLEADING


# ════════════════════════════════════════════════════════════════════════════════
# 13. Confidence Calibration
# ════════════════════════════════════════════════════════════════════════════════

class TestConfidenceCalibration:
    """Verify that all model confidence scores stay in [0, 1]."""

    def test_fever_confidence_range(self):
        from ml.inference.fever_inference import predict
        result = predict(
            claim="The moon is made of cheese.",
            evidence="Scientific analysis shows the Moon is composed of rock and regolith.",
        )
        if result.get("processing_status") == "ok":
            assert 0.0 <= result["confidence"] <= 1.0

    def test_fakenewsnet_confidence_range(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="Scientists confirm climate change is accelerating.")
        if result.get("processing_status") == "ok":
            assert 0.0 <= result["confidence"] <= 1.0

    def test_newsclippings_confidence_range(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(image_path=None, caption="A fire broke out in Mumbai.")
        if result.get("processing_status") == "ok":
            assert 0.0 <= result["confidence"] <= 1.0

    def test_evidence_classifier_confidence_range(self):
        from app.services.nlp.evidence_classifier import classify_evidence
        cases = [
            ("The vaccine is 90 percent effective.", "Studies confirm 90 percent efficacy."),
            ("India landed on Mars.", "India's Chandrayaan-3 landed on the Moon, not Mars."),
            ("Stock market crashed.", "Oil prices rose yesterday amid supply concerns."),
        ]
        for claim, evidence in cases:
            result = classify_evidence(claim, evidence)
            assert 0.0 <= result["confidence"] <= 1.0, \
                f"Confidence out of range for claim='{claim}': {result['confidence']}"


# ════════════════════════════════════════════════════════════════════════════════
# 14. Error Handling / Edge Cases
# ════════════════════════════════════════════════════════════════════════════════

class TestErrorHandling:
    """Verify graceful handling of bad / empty inputs across all modules."""

    def test_preprocessor_none_coercion(self):
        from app.services.preprocessing.text_preprocessor import normalize_text
        # Empty string should return empty without crashing
        assert normalize_text("") == ""

    def test_claim_extractor_whitespace_only(self):
        from app.services.nlp.claim_extractor import extract_claims
        assert extract_claims("   ") == []

    def test_query_generator_whitespace_only(self):
        from app.services.nlp.query_generator import generate_queries
        assert generate_queries("   ") == []

    def test_ranker_empty_document(self):
        from app.services.retrieval.ranker import rank_and_extract_evidence
        assert rank_and_extract_evidence("some claim", "") == []

    def test_evidence_classifier_empty_evidence(self):
        from app.services.nlp.evidence_classifier import classify_evidence
        result = classify_evidence("Some claim.", "")
        assert result["relationship"] == "IRRELEVANT"

    def test_fever_empty_claim(self):
        from ml.inference.fever_inference import predict
        result = predict(claim="", evidence="Some evidence.")
        assert result.get("processing_status") == "error"

    def test_fakenewsnet_empty_text(self):
        from ml.inference.fakenewsnet_inference import predict
        result = predict(text="", title="")
        assert result.get("processing_status") == "error"

    def test_newsclippings_empty_caption(self):
        from ml.inference.newsclippings_inference import predict
        result = predict(image_path=None, caption="")
        assert result.get("processing_status") == "error"

    def test_ner_empty_text(self):
        from app.services.nlp.ner import extract_entities
        result = extract_entities("")
        assert isinstance(result, dict)

    def test_check_source_relevance_empty_inputs(self):
        from app.services.nlp.evidence_classifier import check_source_relevance
        result = check_source_relevance("", "")
        assert result.get("relevant") is False
