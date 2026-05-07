from src.data_loader import load_all_pdfs, split_documents
from src.embedding import EmbeddingManager
from src.vectorstore import VectorStore, RAGRetriever
from src.search import get_llm, rag_simple


def main():
    # ── Step 1: Load PDFs ──
    print("\n=== Step 1: Loading PDFs ===")
    documents = load_all_pdfs("data/text_files")

    # ── Step 2: Split into chunks ──
    print("\n=== Step 2: Splitting Documents ===")
    chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)

    # ── Step 3: Load Embedding Model ──
    print("\n=== Step 3: Loading Embedding Model ===")
    embedding_manager = EmbeddingManager()

    # ── Step 4: Initialize Vector Store ──
    print("\n=== Step 4: Initializing Vector Store ===")
    vector_store = VectorStore(persist_directory="data/vector_store")

    # ── Step 5: Generate Embeddings & Store ──
    print("\n=== Step 5: Generating & Storing Embeddings ===")
    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vector_store.add_documents(chunks, embeddings)

    # ── Step 6: Setup Retriever & LLM ──
    print("\n=== Step 6: Setting up RAG Pipeline ===")
    retriever = RAGRetriever(vector_store, embedding_manager)
    llm = get_llm()

    # ── Step 7: Ask a Question ──
    print("\n=== Step 7: Running RAG Query ===")
    query = "What is Python?"
    answer = rag_simple(query, retriever, llm)
    print(f"\nQ: {query}")
    print(f"A: {answer}")


if __name__ == "__main__":
    main()
