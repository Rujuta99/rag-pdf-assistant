
from PyPDF2 import PdfReader
import os

def extract_text_from_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text_pages = [page.extract_text() for page in reader.pages]
    return text_pages

def extract_text_from_multiple_pdfs(pdf_folder):
    pdf_texts = {}
    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            full_path = os.path.join(pdf_folder, filename)
            pdf_texts[filename] = extract_text_from_pdf(full_path)
    return pdf_texts



def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def chunk_all_pdfs(all_texts, chunk_size=500, overlap=50):
    all_chunks = []
    for pdf_name, pages in all_texts.items():
        for page_number, page_text in enumerate(pages, start=1):
            if page_text:
                page_chunks = chunk_text(page_text, chunk_size, overlap)
                for chunk in page_chunks:
                    all_chunks.append({
                        "pdf_name": pdf_name,
                        "page_number": page_number,
                        "chunk_text": chunk
                    })
    return all_chunks
