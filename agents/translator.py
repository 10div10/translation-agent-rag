"""
Translator Agent — calls Groq's free-tier API (Llama 3.3 70B) with the merged
retrieval context injected into the prompt.
"""
from groq import Groq
from config import GROQ_API_KEY, GROQ_MODEL

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def _build_prompt(state):
    ctx = state["retrieved_context"]
    lines = [
        f"Translate the following text from {state['src_lang']} to {state['tgt_lang']}.",
        f"Domain: {state.get('domain', 'general')}",
        "",
    ]

    if ctx["tm_match"]:
        lines.append(
            f"A very similar sentence was translated before "
            f"(similarity {ctx['tm_match']['similarity']:.2f}):\n"
            f"  Source: {ctx['tm_match']['source']}\n"
            f"  Translation used: {ctx['tm_match']['target']}\n"
            f"Reuse this translation if the new sentence means the same thing."
        )

    if ctx["glossary_terms"]:
        lines.append("Use these approved term translations exactly:")
        for t in ctx["glossary_terms"]:
            lines.append(f"  - \"{t['term']}\" -> \"{t['translation']}\"")

    if ctx["style_examples"]:
        lines.append("Match the tone/register of these reference examples:")
        for ex in ctx["style_examples"]:
            lines.append(f"  - ({ex['register']}) {ex['text']}")

    if state.get("critic_feedback"):
        lines.append(f"\nPrevious attempt was rejected for this reason: {state['critic_feedback']}")
        lines.append("Fix that issue in this attempt.")

    lines.append(f"\nText to translate:\n{state['source_text']}")
    lines.append("\nRespond with ONLY the translated text, nothing else.")
    return "\n".join(lines)


def translate(state):
    prompt = _build_prompt(state)
    client = _get_client()
    resp = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=500,
    )
    state["translation"] = resp.choices[0].message.content.strip()
    state["retry_count"] = state.get("retry_count", 0)
    return state
