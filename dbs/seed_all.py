"""
Run this once after cloning to populate all 3 DBs with sample data:
    python -m dbs.seed_all

Replace/extend these with real data (OPUS corpora for TM, your own glossary,
your own style examples) once you're past the "does it work" stage.
"""
from dbs.translation_memory import tm_store
from dbs.glossary import glossary_store
from dbs.style_examples import style_store


def seed_translation_memory():
    pairs = [
        {"source": "Thank you for your business.", "target": "Merci pour votre confiance.",
         "src_lang": "en", "tgt_lang": "fr"},
        {"source": "Please find attached the invoice.", "target": "Veuillez trouver ci-joint la facture.",
         "src_lang": "en", "tgt_lang": "fr"},
        {"source": "This agreement is binding upon both parties.",
         "target": "Este acuerdo es vinculante para ambas partes.",
         "src_lang": "en", "tgt_lang": "es"},
        {"source": "How are you doing today?", "target": "¿Cómo estás hoy?",
         "src_lang": "en", "tgt_lang": "es"},
    ]
    print(tm_store.build_index(pairs))


def seed_glossary():
    entries = [
        {"term": "force majeure", "translation": "force majeure (keep as-is, legal term)",
         "domain": "legal", "lang_pair": "en-fr"},
        {"term": "indemnify", "translation": "indemniser", "domain": "legal", "lang_pair": "en-fr"},
        {"term": "onboarding", "translation": "intégration", "domain": "hr", "lang_pair": "en-fr"},
        {"term": "checkout", "translation": "paiement", "domain": "ecommerce", "lang_pair": "en-fr"},
    ]
    print(glossary_store.build_index(entries))


def seed_style():
    examples = [
        {"id": "legal_formal_1", "text": "The undersigned parties hereby agree to the following terms.",
         "domain": "legal", "register": "formal", "lang": "en"},
        {"id": "marketing_casual_1", "text": "Hey! Ready to level up your workflow? Let's go 🚀",
         "domain": "marketing", "register": "casual", "lang": "en"},
        {"id": "support_neutral_1", "text": "We're sorry for the inconvenience. Our team is looking into it.",
         "domain": "support", "register": "neutral", "lang": "en"},
    ]
    print(style_store.add_examples(examples))


if __name__ == "__main__":
    seed_translation_memory()
    seed_glossary()
    seed_style()
    print("All DBs seeded.")
