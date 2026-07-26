"""
Router Agent — decides which of the 3 DBs (if any) are worth querying for this
input, instead of always hitting all three. This is the main latency/cost
optimization in the pipeline; log the routing decision so you can report
"average DB hits per query" in your README.
"""
from config import SHORT_TEXT_WORD_LIMIT
from dbs.glossary import glossary_store


def route(state):
    text = state["source_text"]
    domain = state.get("domain")
    word_count = len(text.split())

    decision = {
        "use_tm": word_count >= SHORT_TEXT_WORD_LIMIT,
        "use_glossary": False,
        "use_style": bool(domain),
    }

    # Cheap check: does the glossary have any candidate terms for this domain/text?
    # Doing this here (not inside the graph node) avoids embedding the text twice.
    candidate_terms = glossary_store.find_terms(text, domain=domain)
    decision["use_glossary"] = len(candidate_terms) > 0
    decision["_glossary_hits"] = candidate_terms  # pass along so retrieval node doesn't redo work

    state["routing_decision"] = decision
    return state
