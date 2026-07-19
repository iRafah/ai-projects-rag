# requirements: sentence-transformers, faiss-cpu, openai
import os
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from openai import OpenAI
from google import genai
from dotenv import load_dotenv


load_dotenv()

# Step 1: Prepare documents
documents = [
    "Our refund policy: 15 days, full refund with receipt.",
    "Shipping takes 3-5 business days for domestic orders.",
    "We accept Visa, Mastercard, Pix and PayPal.",
    "Customer support: support@hireflash.com or call 0800-555-444"
]

# Step 2: Create embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents)

# Step 3: Build FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Step 4: Retrieval function
def retrieve(query, k=2):
    query_embedding = model.encode([query])
    distances, indices = index.search(query_embedding, k)
    return [documents[i] for i in indices[0]]

# Step 5: RAG function
def rag_query(query):

    # Retrieve relevant docs
    context = retrieve(query)

    # Create prompt
    prompt = f"""Answer the question based only on this context:

    Context: {chr(10).join(context)}

    Question: {query}

    Answer:"""

    return prompt

    

def rag_openai(query):
    api_key = os.getenv('OPENAI_API_KEY')
    client = OpenAI(api_key=api_key)

    prompt = rag_query(query)

    # Generate response
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content

def rag_gemini(query):
    api_key = os.getenv('GEMINI_API_KEY')
    client = genai.Client(api_key=api_key)
    
    response = client.models.generate_content(
        model='gemini-3.5-flash',
        contents=[query]
    )

    return response.text

# Test it
print(rag_gemini("How long does shipping take?"))
#print(rag_openai("How can I pay it?"))