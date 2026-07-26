import streamlit as st
from graph import run_translation

st.set_page_config(page_title="Multi-DB Translation Agent", page_icon="🌐")
st.title("🌐 Multi-DB Translation Agent")
st.caption(
    "Routes each request across 3 specialized vector DBs — translation memory, "
    "glossary, and style examples — only querying the ones that matter for a given input."
)

with st.form("translate_form"):
    text = st.text_area("Text to translate", height=120,
                         placeholder="e.g. Please find attached the invoice.")
    col1, col2, col3 = st.columns(3)
    with col1:
        src_lang = st.selectbox("Source language", ["en", "fr", "es"], index=0)
    with col2:
        tgt_lang = st.selectbox("Target language", ["fr", "es", "en"], index=0)
    with col3:
        domain = st.selectbox("Domain", ["general", "legal", "hr", "ecommerce", "marketing", "support"])
    submitted = st.form_submit_button("Translate")

if submitted:
    if not text.strip():
        st.warning("Enter some text first.")
    else:
        with st.spinner("Routing across DBs and translating..."):
            domain_arg = None if domain == "general" else domain
            result = run_translation(text, src_lang, tgt_lang, domain_arg)

        st.subheader("Translation")
        st.success(result["translation"])

        st.subheader("Retrieval trace (explainability)")
        decision = result["routing_decision"]
        ctx = result["retrieved_context"]

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Translation Memory", "Hit" if ctx["tm_match"] else ("Queried" if decision["use_tm"] else "Skipped"))
            if ctx["tm_match"]:
                st.caption(f"Similarity: {ctx['tm_match']['similarity']:.2f}")
                st.caption(f"Reused: \"{ctx['tm_match']['target']}\"")
        with c2:
            st.metric("Glossary terms used", len(ctx["glossary_terms"]))
            for t in ctx["glossary_terms"]:
                st.caption(f"\"{t['term']}\" → \"{t['translation']}\"")
        with c3:
            st.metric("Style examples used", len(ctx["style_examples"]))
            for ex in ctx["style_examples"]:
                st.caption(f"({ex['register']}) {ex['text'][:60]}...")

        if result.get("retry_count", 0) > 0:
            st.info(f"Critic requested {result['retry_count']} revision(s) before approving.")
