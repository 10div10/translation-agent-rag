"""
Retrieval node — queries only the DBs the router flagged, and merges results
into a single context block for the translator agent.
"""
from dbs.translation_memory import tm_store
from dbs.style_examples import style_store


def retrieve(state):
    decision = state["routing_decision"]
    text = state["source_text"]
    domain = state.get("domain")

    context = {"tm_match": None, "glossary_terms": [], "style_examples": []}

    if decision["use_tm"]:
        context["tm_match"] = tm_store.query(text)

    if decision["use_glossary"]:
        context["glossary_terms"] = decision.get("_glossary_hits", [])

    if decision["use_style"]:
        context["style_examples"] = style_store.find_style(text, domain=domain)

    state["retrieved_context"] = context
    return state
