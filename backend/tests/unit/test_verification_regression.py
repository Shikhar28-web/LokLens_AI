"""Regression tests for evidence retrieval, FEVER verification, NER, OCR, and image calibration."""

from app.services.image_forensics.ai_score_estimator import estimate_ai_likelihood
from app.services.nlp.evidence_classifier import check_source_relevance, classify_evidence
from app.services.nlp.ner import extract_entities
from app.services.ocr.ocr_engine import format_hierarchical_layout
from app.services.retrieval.ranker import rank_and_extract_evidence
from app.services.verification.multimodal_consistency import analyze_multimodal_consistency


def test_ranker_filters_unrelated_and_weights_authority():
    claim = "NASA Apollo 11 landed humans on the Moon in July 1969."
    doc = (
        "The local farmers market opens every Sunday morning with fresh vegetables. "
        "NASA's Apollo 11 mission successfully landed Neil Armstrong and Buzz Aldrin on the Moon in July 1969. "
        "Basketball playoffs begin next week in Boston."
    )
    high_auth = rank_and_extract_evidence(claim, doc, top_n=3, authority_score=1.0)
    low_auth = rank_and_extract_evidence(claim, doc, top_n=3, authority_score=0.3)

    assert len(high_auth) == 1
    assert "Apollo 11" in high_auth[0]["sentence"]
    assert high_auth[0]["combined_score"] > low_auth[0]["combined_score"]


def test_apollo11_supported_refuted_and_insufficient_evidence():
    evidence = (
        "Apollo 11 was the American spaceflight that first landed humans on the Moon on July 20, 1969, "
        "carrying Neil Armstrong, Buzz Aldrin, and Michael Collins."
    )

    supported = classify_evidence(
        "Apollo 11 landed humans on the Moon in July 1969.",
        evidence,
    )
    assert supported["relationship"] == "SUPPORTS"

    refuted = classify_evidence(
        "Apollo 11 landed humans on Mars in 1969.",
        "NASA records confirm Apollo 11 landed humans on the Moon in 1969, not on Mars; no crewed mission has ever landed on Mars.",
    )
    assert refuted["relationship"] == "CONTRADICTS"

    insufficient = classify_evidence(
        "Apollo 11 carried a secret gold statue inside the lunar module.",
        evidence,
    )
    assert insufficient["relationship"] in ("CONTEXT", "IRRELEVANT")


def test_unrelated_evidence_is_never_contradictory():
    claim = "Apollo 11 landed humans on the Moon in July 1969."
    unrelated = "That bakery with fresh bread from local farms opened yesterday."
    rel = check_source_relevance(claim, unrelated)
    assert rel["relevant"] is False

    res = classify_evidence(claim, unrelated)
    assert res["relationship"] == "IRRELEVANT"

    lack_ev = classify_evidence(
        claim,
        "There is no evidence confirming the exact weight of the Apollo 11 rock box.",
    )
    assert lack_ev["relationship"] != "CONTRADICTS"


def test_ner_apollo11_and_celestial_bodies():
    text = "NASA launched Apollo 11 and Neil Armstrong walked on the Moon in July 1969."
    ents = extract_entities(text)
    assert "Neil Armstrong" in ents["persons"]
    assert "NASA" in ents["orgs"]
    assert "Moon" in ents["celestial_bodies"]
    assert "Moon" not in ents["persons"]
    assert "Moon" not in ents["orgs"]


def test_ocr_layout_preserves_raw_text_when_region_raw_empty():
    regions = [
        {
            "text": "Apollo",
            "raw_text": "",
            "confidence": 0.95,
            "bbox": [10, 10, 60, 30],
            "center_x": 35,
            "center_y": 20,
            "width": 50,
            "height": 20,
            "block": 1,
        },
        {
            "text": "11",
            "raw_text": "",
            "confidence": 0.96,
            "bbox": [65, 10, 85, 30],
            "center_x": 75,
            "center_y": 20,
            "width": 20,
            "height": 20,
            "block": 1,
        },
    ]
    processed, raw, conf = format_hierarchical_layout(regions)
    assert processed.strip() != ""
    assert raw.strip() != ""
    assert "Apollo" in raw
    assert conf > 0.9


def test_image_calibration_does_not_treat_possibly_ai_as_manipulation():
    res = estimate_ai_likelihood({"ela": 0.15, "noise": 0.15, "frequency": 0.65, "copy_move": 0.05})
    assert res["ai_likelihood_label"] != "POSSIBLY_AI_GENERATED"

    consistency = analyze_multimodal_consistency(
        ocr_text="Apollo 11 Moon landing",
        exif_json={"DateTimeOriginal": "1969:07:20 20:17:00"},
        claim_texts=["Apollo 11 landed on the Moon in 1969"],
        raw_input_text=None,
        phash_match_verdict="NO_MATCH_FOUND",
        noise_anomaly=0.15,
        ela_score=0.15,
        ai_likelihood_label="POSSIBLY_AI_GENERATED",
    )
    assert not any(f.startswith("AI_GENERATED:") for f in consistency["flags"])
    assert "ai_advisory" in consistency["signals"]
