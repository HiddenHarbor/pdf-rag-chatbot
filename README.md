# PDF RAG Chatbot

A proof-of-concept Streamlit app for asking questions about a PDF. It extracts text, splits it into page-labelled chunks, creates OpenAI embeddings, stores the chunks in ChromaDB, retrieves relevant passages, and asks GPT-4o mini to answer using those passages.

## Features

- Upload a PDF and preview its extracted text chunks.
- Preserve page numbers as chunk metadata.
- Cache PDF processing and embeddings for the current browser session, so asking follow-up questions about the same PDF does not repeat the embedding request.
- Retrieve the three closest chunks for a question and pass their page labels to the model.
- Show the retrieved source pages and chunks alongside the answer.

## How it works

```text
PDF → text extraction → page-aware chunks → OpenAI embeddings → ChromaDB retrieval → GPT-4o mini answer with page citations
```

## Requirements

- Python 3.13 (the version used to build this project)
- Git
- An OpenAI API account with API billing or credits enabled

ChatGPT subscriptions and OpenAI API billing are separate. The app makes API requests for embeddings and answers, which can incur usage charges. Keep your API key private.

## Run locally on macOS

### 1. Clone the repository

Copy the HTTPS clone URL from this repository's GitHub page, then run:

```bash
git clone https://github.com/YOUR-GITHUB-USERNAME/pdf-rag-chatbot.git
cd pdf-rag-chatbot
```

Replace `YOUR-GITHUB-USERNAME` with the account that owns the repository.

### 2. Create and activate a virtual environment

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
```

Check that the Python version printed by the first command is 3.13. The activated environment should show `(.venv)` at the start of your Terminal prompt.

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the project packages and their installed versions so another environment can recreate the setup. The main libraries are Streamlit, pypdf, LangChain, ChromaDB, the OpenAI Python client, and python-dotenv.

### 4. Add your OpenAI API key

Copy the example environment file and edit `.env`:

```bash
cp .env.example .env
```

Open `.env` in your editor and replace the placeholder with your own API key:

```text
OPENAI_API_KEY=your_openai_api_key_here
```

Do not commit `.env` or share your key. `.env` is excluded by `.gitignore`; `.env.example` contains only a placeholder.

### 5. Start the app

```bash
streamlit run app.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) to open in your browser.

## Use the app

1. Upload a text-based PDF.
2. Wait for the chunks and embeddings to be prepared.
3. Enter a question about the document.
4. Review the answer, the retrieved source pages, and the passages shown under **View Retrieved Chunks**.

The listed source pages are the retrieved passages supplied to the model. The model is prompted to cite those pages in its answer, but generated answers should still be checked against the displayed passages.

## Current limitations

- Scanned PDFs may not contain extractable text; OCR is not implemented yet.
- ChromaDB uses an in-memory client, so its collections are lost when the app process stops.
- The app retrieves the three closest chunks. A Chroma distance is a retrieval measure, not a calibrated confidence percentage.
- The PDF cache is scoped to the current Streamlit browser session and keeps up to three processed PDFs.

## Project dependencies

The exact pinned dependencies are listed in [`requirements.txt`](requirements.txt). The local API key belongs in `.env`, which is ignored by Git.

## Troubleshooting

If ChromaDB fails to install due to bcrypt build issues on older macOS environments:

```bash
pyhton -m pip install "bcrypt<5" chromadb
```