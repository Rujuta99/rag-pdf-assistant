# main.py
from pdf_processing import extract_text_from_multiple_pdfs, chunk_all_pdfs
from embeddings import create_faiss_index, get_embedding
from retrieval import retrieve_similar_chunks
from rag_model import generate_rag_answer

# Extract & chunk PDFs
pdf_folder = "pdfs"
all_texts = extract_text_from_multiple_pdfs(pdf_folder)
pdf_chunks = chunk_all_pdfs(all_texts, chunk_size=500, overlap=50)

#Create FAISS index
index, metadata_list = create_faiss_index(pdf_chunks)

#Ask a query
query = "Explain the RAG pipeline from the PDFs"
top_chunks = retrieve_similar_chunks(query, index, metadata_list, get_embedding, k=5)
answer = generate_rag_answer(query, top_chunks)

print("Answer:\n", answer)


