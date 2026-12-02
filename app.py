import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.title("PDF RAG Chatbot")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type="pdf"
)

if uploaded_file:
    st.success(f"Uploaded: {uploaded_file.name}")

    pdf = PdfReader(uploaded_file)
    st.write(f"Pages: {len(pdf.pages)}")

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
        metadatas=[{"page": page_number} for page_number in range(1, len(page_texts) + 1)],
    )

    st.write(f"Created {len(chunks)} text chunks")

    with st.expander("Preview first chunk"):
        if chunks:
            st.write(f"Page: {chunks[0].metadata['page']}")
            st.text(chunks[0].page_content)
        else:
            st.write("No extractable text found.")