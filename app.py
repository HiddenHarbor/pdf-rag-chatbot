import hashlib
import io
import os

import chromadb
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader


# Configuration
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.error("OPENAI_API_KEY not found in .env file")
    st.stop()


# Cache reusable clients for this browser session
@st.cache_resource(scope="session")
def get_embedding_model():
    return OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=OPENAI_API_KEY,
    )


@st.cache_resource(scope="session")
def get_openai_client():
    return OpenAI(api_key=OPENAI_API_KEY)


@st.cache_resource(scope="session")
def get_chroma_client():
    return chromadb.Client()


# Cache chunks and embeddings by the PDF contents
@st.cache_data(
    scope="session",
    max_entries=3,
    show_spinner=False,
)
def process_pdf(pdf_bytes):
    pdf = PdfReader(io.BytesIO(pdf_bytes))
    page_count = len(pdf.pages)

    page_texts = [
        page.extract_text() or ""
        for page in pdf.pages
    ]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.create_documents(
        page_texts,
        metadatas=[
            {"page": page_number}
            for page_number in range(1, len(page_texts) + 1)
        ],
    )

    chunk_texts = [
        chunk.page_content
        for chunk in chunks
    ]

    chunk_metadata = [
        chunk.metadata
        for chunk in chunks
    ]

    if not chunk_texts:
        return page_count, [], [], []

    embedding_model = get_embedding_model()
    embeddings = embedding_model.embed_documents(chunk_texts)

    return page_count, chunk_texts, chunk_metadata, embeddings


# App UI
st.title("PDF RAG Chatbot")
st.write("Upload a PDF and ask questions about its contents.")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf",
)

if uploaded_file:
    pdf_bytes = uploaded_file.getvalue()
    pdf_id = hashlib.sha256(pdf_bytes).hexdigest()[:16]

    with st.spinner("Processing PDF..."):
        page_count, chunk_texts, chunk_metadata, embeddings = process_pdf(
            pdf_bytes
        )

    st.success(f"Uploaded: {uploaded_file.name}")
    st.write(f"Pages: {page_count}")

    if not chunk_texts:
        st.warning(
            "No extractable text was found. This may be a scanned PDF "
            "that needs OCR."
        )
        st.stop()

    st.write(f"Created {len(chunk_texts)} text chunks")

    # Preview the first chunk
    with st.expander("Preview First Chunk"):
        st.write(f"Page: {chunk_metadata[0]['page']}")
        st.text(chunk_texts[0])

    # Use a distinct ChromaDB collection for each PDF's contents
    chroma_client = get_chroma_client()
    collection = chroma_client.get_or_create_collection(
        name=f"pdf_{pdf_id}"
    )

    expected_ids = [
        str(index)
        for index in range(len(chunk_texts))
    ]

    existing_ids = collection.get()["ids"]

    if existing_ids != expected_ids:
        if existing_ids:
            collection.delete(ids=existing_ids)

        collection.add(
            ids=expected_ids,
            documents=chunk_texts,
            embeddings=embeddings,
            metadatas=chunk_metadata,
        )

    st.success("PDF chunks are ready in ChromaDB")

    # Ask a question
    question = st.text_input("Ask a question about the PDF")

    if question:
        embedding_model = get_embedding_model()

        with st.spinner("Searching document..."):
            question_embedding = embedding_model.embed_query(question)

            results = collection.query(
                query_embeddings=[question_embedding],
                n_results=min(3, collection.count()),
                include=["documents", "metadatas", "distances"],
            )

        retrieved_docs = results["documents"][0]
        retrieved_metadata = results["metadatas"][0]
        retrieved_distances = results["distances"][0]

        # Include page labels in the context sent to GPT
        context = "\n\n".join(
            f"[Page {metadata['page']}]\n{document}"
            for document, metadata in zip(
                retrieved_docs,
                retrieved_metadata,
            )
        )

        source_pages = list(
            dict.fromkeys(
                metadata["page"]
                for metadata in retrieved_metadata
            )
        )

        prompt = f"""
You are answering questions about a PDF document.

Use only the information contained in the context below.
Cite page numbers for factual claims using the format [Page 12].
Only cite page numbers that appear in the context.
If the answer is not supported by the context, reply:
"I couldn't find that information in the PDF."

Context:
{context}

Question:
{question}
"""

        openai_client = get_openai_client()

        with st.spinner("Generating answer..."):
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            )

        answer = response.choices[0].message.content

        st.subheader("Answer")
        st.write(answer)

        source_list = ", ".join(
            f"Page {page}"
            for page in source_pages
        )
        st.caption(f"Retrieved source pages supplied to the answer: {source_list}")

        # Show the passages sent to GPT
        with st.expander("View Retrieved Chunks"):
            for document, metadata, distance in zip(
                retrieved_docs,
                retrieved_metadata,
                retrieved_distances,
            ):
                st.markdown(f"### Page {metadata['page']}")
                st.caption(
                    f"Chroma distance: {distance:.4f} "
                    "(lower means closer; this is not a confidence percentage)"
                )
                st.write(document)