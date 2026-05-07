# RAG Pipeline — PDF Question Answering

A Retrieval Augmented Generation (RAG) pipeline that loads PDFs, stores embeddings in ChromaDB, and answers questions using Groq LLM.

## Project Structure

```
My-work/
├── app.py                  # Main pipeline runner
├── .venv/src/
│   ├── data_loader.py      # Load and split PDFs
│   ├── embedding.py        # Sentence embedding model
│   ├── vectorstore.py      # ChromaDB store + RAG retriever
│   └── search.py           # LLM + RAG query function
├── data/
│   └── text_files/         # Put your PDFs here
├── notebook/
│   └── pdf_loader.ipynb    # Jupyter notebook for experimentation
└── requirements.txt        # Project dependencies
```

## Setup

1. Clone the repo:
```bash
git clone https://github.com/yourusername/your-repo-name.git
cd your-repo-name
```

2. Create virtual environment and install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file and add your Groq API key:
```
GROQ_API_KEY=your_groq_api_key_here
```

4. Add your PDF files to `data/text_files/`

## Run

```bash
python app.py
```

## Pipeline

```
PDFs → Load → Split → Embed → ChromaDB     ← Ingestion (once)
                                    ↓
Query → Embed → Search → Chunks → LLM → Answer  ← Retrieval (every question)
```

## Tech Stack

- LangChain — document loading and splitting
- SentenceTransformers — text embeddings (all-MiniLM-L6-v2)
- ChromaDB — vector database
- Groq + Llama 3 — LLM for answer generation
