"""
Critic Agent — checks the translation against the retrieved context (glossary
terms used correctly, TM reused when available) and either approves it or
sends it back to the translator with feedback, same Critic-Writer loop
pattern as the resume generator project.
"""
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL, MAX_CRITIC_RETRIES

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def critique(state):
    ctx = state["retrieved_context"]
    translation = state["translation"]

    # Fast deterministic checks first (cheap, no LLM call needed)
    missing_terms = [
        t["term"] for t in ctx["glossary_terms"]
        if t["translation"].split(" (")[0].lower() not in translation.lower()
    ]
    if missing_terms and state.get("retry_count", 0) < MAX_CRITIC_RETRIES:
        state["critic_feedback"] = f"Missing required glossary term(s): {', '.join(missing_terms)}"
        state["critic_approved"] = False
        state["retry_count"] = state.get("retry_count", 0) + 1
        return state

    # LLM-based check for tone/meaning only if there's a style example to check against
    if ctx["style_examples"] and state.get("retry_count", 0) < MAX_CRITIC_RETRIES:
        example = ctx["style_examples"][0]["text"]
        prompt = (
            f"Reference tone example: \"{example}\"\n"
            f"Translation to check: \"{translation}\"\n\n"
            "Does the translation roughly match this tone/register (formal vs casual)? "
            "Reply with exactly one word: YES or NO."
        )
        resp = _get_client().chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5,
        )
        verdict = resp.choices[0].message.content.strip().upper()
        if "NO" in verdict:
            state["critic_feedback"] = "Tone/register doesn't match the expected style example."
            state["critic_approved"] = False
            state["retry_count"] = state.get("retry_count", 0) + 1
            return state

    state["critic_approved"] = True
    state["critic_feedback"] = None
    return state
