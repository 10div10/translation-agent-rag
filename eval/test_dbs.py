"""
Tests that don't require a Groq API key — pure DB build/query logic.
These are the ones CI runs on every push. Agent/graph tests that hit the
Groq API are kept separate (test_agents.py) and skipped in CI unless a
key is present, so the pipeline stays free to run on every push.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from dbs.translation_memory import tm_store
from dbs.glossary import glossary_store
from dbs.style_examples import style_store


@pytest.fixture(scope="module", autouse=True)
def seeded_dbs(tmp_path_factory):
    tm_store.build_index([
        {"source": "Thank you for your business.", "target": "Merci pour votre confiance.",
         "src_lang": "en", "tgt_lang": "fr"},
        {"source": "Please find attached the invoice.", "target": "Veuillez trouver ci-joint la facture.",
         "src_lang": "en", "tgt_lang": "fr"},
    ])
    glossary_store.build_index([
        {"term": "force majeure", "translation": "force majeure", "domain": "legal", "lang_pair": "en-fr"},
        {"term": "onboarding", "translation": "intégration", "domain": "hr", "lang_pair": "en-fr"},
    ])
    style_store.add_examples([
        {"id": "t1", "text": "The undersigned parties hereby agree.", "domain": "legal",
         "register": "formal", "lang": "en"},
    ])
    yield


def test_tm_query_hits_similar_sentence():
    result = tm_store.query("Thank you so much for your business!")
    assert result is not None
    assert "Merci" in result["target"]


def test_tm_query_misses_unrelated_sentence():
    result = tm_store.query("The weather is nice today in Tokyo.")
    assert result is None


def test_glossary_finds_exact_term():
    hits = glossary_store.find_terms("This contract includes a force majeure clause.", domain="legal")
    terms = [h["term"] for h in hits]
    assert "force majeure" in terms


def test_glossary_respects_domain_filter():
    hits = glossary_store.find_terms("Our onboarding process is smooth.", domain="legal")
    terms = [h["term"] for h in hits]
    assert "onboarding" not in terms


def test_style_returns_domain_examples():
    hits = style_store.find_style("We agree to the terms outlined below.", domain="legal")
    assert len(hits) >= 1
    assert hits[0]["domain"] == "legal"
