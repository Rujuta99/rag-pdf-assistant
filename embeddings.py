# embeddings.py
import openai
import faiss
import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def get_embedding(text, model="text-embedding-3-small"):
    response = client.embeddings.create(
        model=model,
        input=text
    )
    return response.data[0].embedding
def create_faiss_index(chunks):
   
    first_vector = get_embedding(chunks[0]['chunk_text'])
    embedding_dim = len(first_vector)


    index = faiss.IndexFlatL2(embedding_dim)
    metadata_list = []

   
    index.add(np.array([first_vector], dtype='float32'))
    metadata_list.append({
        "pdf_name": chunks[0]['pdf_name'],
        "page_number": chunks[0]['page_number'],
        "chunk_text": chunks[0]['chunk_text']
    })

    
    for chunk in chunks[1:]:
        vector = get_embedding(chunk['chunk_text'])
        index.add(np.array([vector], dtype='float32'))
        metadata_list.append({
            "pdf_name": chunk['pdf_name'],
            "page_number": chunk['page_number'],
            "chunk_text": chunk['chunk_text']
        })

    return index, metadata_list
