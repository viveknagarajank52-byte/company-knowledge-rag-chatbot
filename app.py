"""Streamlit chat interface for the company knowledge RAG application."""

import os

import streamlit as st
from dotenv import load_dotenv

from rag import answer_question, ingest_pdf, load_vector_store

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", page_icon="💬")
st.title("💬 Company Knowledge Chatbot")

groq_api_key = os.getenv("GROQ_API_KEY", "")
pinecone_api_key = os.getenv("PINECONE_API_KEY", "")

if not groq_api_key or not pinecone_api_key:
    st.warning("Set GROQ_API_KEY and PINECONE_API_KEY in your .env file.")
else:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_ended" not in st.session_state:
        st.session_state.chat_ended = False

    if not st.session_state.chat_ended:
        upload_column, button_column = st.columns([4, 1])
        with upload_column:
            uploaded_pdf = st.file_uploader(
                "Choose a PDF to add to the knowledge base",
                type=["pdf"],
            )
        with button_column:
            ingest_clicked = st.button("Ingest PDF")

        if ingest_clicked and not uploaded_pdf:
            st.warning("Choose a PDF before clicking Ingest PDF.")
        elif ingest_clicked and uploaded_pdf:
            with st.spinner("Adding PDF to the knowledge base..."):
                chunk_count = ingest_pdf(uploaded_pdf, pinecone_api_key)
            st.success(f"Added {chunk_count} text chunks to the knowledge base.")

        @st.cache_resource
        def get_vector_store(api_key: str):
            return load_vector_store(api_key)

        database = get_vector_store(pinecone_api_key)

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if st.session_state.chat_ended:
        st.info("This chat has ended. You can close this browser tab.")
    elif question := st.chat_input("Ask me anything about company policy:"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        if question.strip().casefold() == "bye":
            farewell = "Goodbye! This chat has ended. You can close this browser tab."
            st.session_state.messages.append(
                {"role": "assistant", "content": farewell}
            )
            st.session_state.chat_ended = True
            with st.chat_message("assistant"):
                st.markdown(farewell)
        else:
            answer = answer_question(question, database, groq_api_key)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)
