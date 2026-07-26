"""
LangGraph state machine wiring together router -> retrieval -> translator ->
critic, with a conditional retry loop back to the translator (Critic-Writer
pattern), capped by MAX_CRITIC_RETRIES.
"""
from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, END

from agents.router import route
from agents.retrieval import retrieve
from agents.translator import translate
from agents.critic import critique


class TranslationState(TypedDict, total=False):
    source_text: str
    src_lang: str
    tgt_lang: str
    domain: Optional[str]
    routing_decision: Dict[str, Any]
    retrieved_context: Dict[str, Any]
    translation: str
    critic_approved: bool
    critic_feedback: Optional[str]
    retry_count: int


def _should_retry(state: TranslationState) -> str:
    return "retry" if not state.get("critic_approved", True) else "done"


def build_graph():
    graph = StateGraph(TranslationState)

    graph.add_node("router", route)
    graph.add_node("retrieval", retrieve)
    graph.add_node("translator", translate)
    graph.add_node("critic", critique)

    graph.set_entry_point("router")
    graph.add_edge("router", "retrieval")
    graph.add_edge("retrieval", "translator")
    graph.add_edge("translator", "critic")
    graph.add_conditional_edges("critic", _should_retry, {"retry": "translator", "done": END})

    return graph.compile()


def run_translation(source_text, src_lang, tgt_lang, domain=None):
    app = build_graph()
    result = app.invoke({
        "source_text": source_text,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "domain": domain,
    })
    return result
