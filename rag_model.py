
import openai
from openai import OpenAI
import os
from dotenv import load_dotenv
load_dotenv()


client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def generate_rag_answer(query, chunks, model="gpt-3.5-turbo", temperature=0.2):
    
    context_text = ""
    for chunk in chunks:
        context_text += f"{chunk['chunk_text']}\n\n"

    messages = [
        {"role": "system", "content": "You are an AI assistant that answers questions based on provided documents."},
        {"role": "user", "content": f"{context_text}\nQuestion: {query}"}
    ]

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature
    )

    answer = response.choices[0].message.content
    return answer
