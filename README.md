# RAG PDF Assistant

A multi-PDF question-answering app using retrieval-augmented generation (RAG).  
Upload multiple PDFs, ask questions, and get context-aware answers with sources. Built with Streamlit, FAISS, and OpenAI.

## Features

- Upload multiple PDF files.
- Automatically chunks PDFs and builds a FAISS vector index.
- Ask questions via a friendly UI.
- Answers are context-aware and sources are cited separately.
- Session history of Q&A is displayed in nicely formatted colored cards.

## Tech Stack

- Python 3.10+
- Streamlit (UI)
- PyPDF2 (PDF text extraction)
- FAISS (vector similarity search)
- OpenAI API (RAG and embeddings)

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Set up OpenAI API key
#Create a .env file in the project root with the following content
OPENAI_API_KEY=your_openai_api_key_here

# Run the app
streamlit run app.py

```

## Usage

1. Upload one or more PDF files.
2. Enter a question in the input box and click "Ask".
3. View context-aware answers and sources below.
4. Session history is displayed in colored cards for easy reference.




