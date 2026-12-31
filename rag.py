"""Document ingestion and retrieval-augmented answer generation."""

import argparse
import os
import re
from pathlib import Path
from typing import BinaryIO

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
from pypdf import PdfReader

load_dotenv()

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-demo1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-oss-20b")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")


def _require_api_key(value: str | None, variable_name: str) -> str:
    api_key = value or os.getenv(variable_name)
    if not api_key:
        raise ValueError(
            f"{variable_name} is required. Add it to .env or provide it in the app."
        )
    return api_key


def _create_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def load_vector_store(pinecone_api_key: str | None = None) -> PineconeVectorStore:
    """Connect to the configured Pinecone index."""
    api_key = _require_api_key(pinecone_api_key, "PINECONE_API_KEY")
    os.environ["PINECONE_API_KEY"] = api_key
    return PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=_create_embeddings(),
    )


def ingest_pdf(
    pdf_source: str | Path | BinaryIO,
    pinecone_api_key: str | None = None,
) -> int:
    """Extract, chunk, and upload a PDF path or binary stream."""
    api_key = _require_api_key(pinecone_api_key, "PINECONE_API_KEY")
    if hasattr(pdf_source, "seek"):
        pdf_source.seek(0)
    reader = PdfReader(str(pdf_source) if isinstance(pdf_source, Path) else pdf_source)
    text = " ".join(
        re.sub(r"\s+", " ", page.extract_text() or "").strip()
        for page in reader.pages
    ).strip()
    if not text:
        raise ValueError(f"No extractable text found in PDF: {pdf_source}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=25,
    ).split_text(text)
    if not chunks:
        raise ValueError(f"No text chunks were created from PDF: {pdf_source}")

    embeddings = _create_embeddings()
    pinecone = Pinecone(api_key=api_key)
    if INDEX_NAME not in pinecone.list_indexes().names():
        dimension = len(embeddings.embed_query("dimension check"))
        pinecone.create_index(
            name=INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=os.getenv("PINECONE_CLOUD", "aws"),
                region=os.getenv("PINECONE_REGION", "us-east-1"),
            ),
        )

    PineconeVectorStore.from_texts(
        texts=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME,
    )
    return len(chunks)


def answer_question(
    question: str,
    database: PineconeVectorStore,
    groq_api_key: str | None = None,
) -> str:
    """Retrieve relevant document context and ask the configured chat model."""
    results = database.similarity_search(question, k=3)
    context = (
        "\n\n".join(result.page_content for result in results)
        if results
        else "No relevant context found."
    )

    client = OpenAI(
        base_url=GROQ_BASE_URL,
        api_key=_require_api_key(groq_api_key, "GROQ_API_KEY"),
    )
    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the provided context. "
                    "If the answer is missing, say I don't know."
                ),
            },
            {
                "role": "user",
                "content": f"Context: {context}\nQuestion: {question}",
            },
        ],
    )
    return completion.choices[0].message.content or ""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest a PDF into the Pinecone RAG index."
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        help="Path to the PDF file to ingest",
    )
    args = parser.parse_args()
    pdf_path = args.pdf_path or input("Enter the PDF file path: ").strip()
    if not pdf_path:
        parser.error("a PDF file path is required")
    chunk_count = ingest_pdf(pdf_path)
    print(f"Ingested {chunk_count} chunks into Pinecone index '{INDEX_NAME}'.")


if __name__ == "__main__":
    main()
