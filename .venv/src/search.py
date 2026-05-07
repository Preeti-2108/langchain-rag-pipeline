import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import List, Dict, Any

load_dotenv()

# Load API key from .env file (safer than hardcoding)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


def get_llm(model_name: str = "llama-3.1-8b-instant", temperature: float = 0.1, max_tokens: int = 1024) -> ChatGroq:
    """Initialize and return the Groq LLM."""
    return ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )


def rag_simple(query: str, retriever, llm, top_k: int = 3) -> str:
    """Run a simple RAG pipeline: retrieve context and generate an answer."""

    # Step 1 - Retrieve relevant chunks
    results = retriever.retrieve(query, top_k=top_k)
    context = "\n\n".join([doc['content'] for doc in results]) if results else ""

    if not context:
        return "No relevant documents found to answer the question."

    # Step 2 - Build prompt
    prompt = f"""Use the following context to answer the question concisely.

Context:
{context}

Question: {query}

Answer:"""

    # Step 3 - Generate answer
    response = llm.invoke(prompt)
    return response.content
