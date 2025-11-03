

import os
import streamlit as st
from PyPDF2 import PdfReader
import numpy as np
import faiss

from pdf_processing import chunk_text
from embeddings import create_faiss_index, get_embedding
from retrieval import retrieve_similar_chunks
from rag_model import generate_rag_answer


st.set_page_config(
    page_title="PDF Multi-Document RAG QA",
    layout="wide",
)

st.markdown(
    """
    <style>
    * Entire page background */
    .stApp {
        background-color: #121212;  /* dark purple/blue shade */
        color: #F0F0F0;             /* light text color for readability */
        font-family: 'Segoe UI', sans-serif;
    }

    /* Title */
    h1 {
        color: #E76F51;
        font-size: 32px;
        font-weight: bold;
    }

    /* Answer cards */
    .answer-card {
        background-color: #F1FAEE;
        border-radius: 12px;
        padding: 15px;
        margin-bottom: 12px;
        box-shadow: 2px 2px 8px rgba(0,0,0,0.1);
    }

    /* Source text inside expander */
    .source-text {
        font-size: 13px;
        color: #6C757D;
        margin-left: 10px;
    }

    /* Button */
    div.stButton > button {
        background-color: #E76F51;
        color: white;
        border-radius: 8px;
        height: 40px;
        width: 120px;
        font-weight: bold;
    }

    /* Uploaded file text */
    .css-1d391kg .css-1q8dd3e input {
        color: #1A202C !important;  /* dark text for filenames */
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.title("PDF Multi-Document RAG QA")

st.write("Upload PDFs and ask questions about their content. Answers are context-aware and cite sources!")




uploaded_files = st.file_uploader(
    "Upload PDFs", type="pdf", accept_multiple_files=True
)


if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "metadata_list" not in st.session_state:
    st.session_state.metadata_list = None
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks = []
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []


def extract_text_from_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    return [page.extract_text() for page in reader.pages]

def chunk_pdf_file(pdf_file, chunk_size=500, overlap=50):
    pdf_name = pdf_file.name
    pages = extract_text_from_pdf(pdf_file)
    chunks = []
    for page_number, page_text in enumerate(pages, start=1):
        if page_text:
            page_chunks = chunk_text(page_text, chunk_size, overlap)
            for chunk in page_chunks:
                chunks.append({
                    "pdf_name": pdf_name,
                    "page_number": page_number,
                    "chunk_text": chunk
                })
    return chunks

# Process Uploaded PDFs
if uploaded_files:
    st.session_state.all_chunks = []
    for pdf_file in uploaded_files:
        st.session_state.all_chunks.extend(chunk_pdf_file(pdf_file))

    # Automatically create FAISS index
    with st.spinner("Creating embeddings & FAISS index..."):
        index, metadata_list = create_faiss_index(st.session_state.all_chunks)
        st.session_state.faiss_index = index
        st.session_state.metadata_list = metadata_list
    #st.success(f"FAISS index created with {index.ntotal} chunks!")


# Query Section with Button 
if st.session_state.faiss_index:
    query = st.text_input("Enter your question:", key="user_query")
    
    # Button to execute the query
    if st.button("Ask", key="ask_button") and query:
        with st.spinner("Retrieving answer..."):
            top_chunks = retrieve_similar_chunks(
                query,
                st.session_state.faiss_index,
                st.session_state.metadata_list,
                get_embedding,
                k=5
            )
            answer = generate_rag_answer(query, top_chunks)

        # Save to history
        st.session_state.qa_history.append({
            "query": query,
            "answer": answer,
            "sources": top_chunks
        })




# Display QA History 
if st.session_state.qa_history:
    st.subheader("📖 Previous Questions & Answers")
    
    for i, qa in enumerate(reversed(st.session_state.qa_history), 1):
        # Question
        st.markdown(f"""
        <div style="
            background-color:#1C1F26;
            padding:12px;
            border-radius:10px;
            margin-bottom:6px;
            font-weight:bold;
            color: #66B2FF;">
            Q{i}: {qa['query']}
        </div>
        """, unsafe_allow_html=True)

        # Answer
        st.markdown(f"""
        <div style="
            background-color:#424d5c;
            padding:12px;
            border-radius:10px;
            margin-bottom:6px;
            color:#EEEEEE;">
            A{i}: {qa['answer']}
        </div>
        """, unsafe_allow_html=True)

        # Sources
        st.markdown("<div style='margin-left:10px; margin-bottom:12px;'>", unsafe_allow_html=True)
        st.markdown("<b>Sources:</b>", unsafe_allow_html=True)
        for chunk in qa["sources"]:
            st.markdown(f"""
                <div style="
                    background-color:#393E46;
                    padding:6px;
                    border-radius:8px;
                    margin:2px 0;
                    font-size:13px;
                    color:#FFD369;">
                    {chunk['pdf_name']} (Page {chunk['page_number']})
                </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)



