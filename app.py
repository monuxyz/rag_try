import streamlit as st
from rag_pipeline import generate_answer

st.set_page_config(page_title="RAG YouTube QA")

st.title("🎥 YouTube RAG System")
st.write("Ask questions from the videos")

query = st.text_input("Enter your question:")

if query:
    with st.spinner("Thinking..."):
        try:
            answer, sources = generate_answer(query)

            st.subheader("Answer")
            st.write(answer)

            st.subheader("Sources")
            for i, s in enumerate(sources, 1):
                with st.expander(f"[{i}] {s.get('video_title', s['source'])}  —  ⏱ {s.get('timestamp', 'N/A')}"):
                    st.markdown(f"**Video:** {s.get('video_title', s['source'])}")
                    st.markdown(f"**Timestamp:** `{s.get('timestamp', 'N/A')}`")
                    st.markdown(f"**Watch here:** [▶ Open at {s.get('timestamp', '')}]({s.get('url', '#')})")
                    st.caption(s['text'][:300] + "...")

        except Exception as e:
            st.error(f"Error: {e}")