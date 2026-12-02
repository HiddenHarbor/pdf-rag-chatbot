# PDF RAG Chatbot

A Streamlit app that uploads a PDF, extracts its text, and splits it into chunks while keeping page numbers.

## Current features

- Upload a PDF
- Display the number of pages
- Extract text from each page
- Split text into chunks with LangChain
- Preview the first chunk and its source page

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py