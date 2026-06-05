# RAG Architecture Design - DSA Learning Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers Data Structures & Algorithms questions using context retrieved from PDF documents.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Interface                            │
│                    (Streamlit - app.py)                          │
└─────────────────────────┬───────────────────────────────────────┘
                          │ User Query
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                     RAG Pipeline                                 │
│  ┌────────────────┐    ┌────────────────┐    ┌───────────────┐  │
│  │   Embedding    │───▶│  Vector Search │───▶│   Retrieved   │  │
│  │  (mxbai-embed) │    │   (ChromaDB)   │    │   Documents   │  │
│  └────────────────┘    └────────────────┘    └───────┬───────┘  │
│                                                       │          │
│  ┌────────────────┐    ┌────────────────┐            │          │
│  │    Response    │◀───│  LLM (Ollama)  │◀───────────┘          │
│  │   Generation   │    │   Llama 3.2    │   Context + Query     │
│  └────────────────┘    └────────────────┘                       │
└─────────────────────────────────────────────────────────────────┘
```

## Components

### 1. Document Ingestion (`vector.py`)
- Reads PDF documents using `pypdf`
- Extracts text page-by-page into a DataFrame
- Generates embeddings using `OllamaEmbeddings` (mxbai-embed-large model)
- Stores document vectors in ChromaDB for persistent retrieval

### 2. Retrieval System (`vector.py`)
- Performs semantic similarity search against the vector database
- Returns top-k relevant documents with similarity scores
- Uses L2 distance metric, converted to similarity percentage

### 3. LLM Integration (`app.py`, `main.py`)
- Uses Ollama for local LLM inference (Llama 3.2)
- LangChain for prompt templating and chain orchestration
- Streaming responses for better UX

### 4. Web Interface (`app.py`)
- Streamlit-based chat interface
- Displays retrieved documents with similarity scores
- Shows token breakdown and cost estimates
- Maintains chat history in session state

### 5. Cost Estimation (`cost_calculator.py`)
- Estimates token usage per request
- Compares costs across models (GPT-4o, Claude 3.5, etc.)
- Projects costs at scale (daily/monthly/yearly)

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM | Ollama (Llama 3.2) |
| Embeddings | mxbai-embed-large |
| Vector DB | ChromaDB |
| Framework | LangChain |
| UI | Streamlit |
| PDF Parsing | pypdf |

## Project Structure

```
├── app.py                 # Streamlit web application
├── vector.py              # Document ingestion & retrieval
├── main.py                # CLI chatbot interface
├── rag_code.py            # Basic RAG prototype
├── cost_calculator.py     # LLM cost estimation utilities
├── chroma_langchain_db/   # Persistent vector store
└── sorting_techniques_arrays.pdf  # Source document
```

## How It Works

1. **Indexing Phase**: PDF is parsed → text chunked by page → embeddings generated → stored in ChromaDB

2. **Query Phase**: 
   - User asks a question
   - Query is embedded using same model
   - Top 5 similar documents retrieved from ChromaDB
   - Documents + query sent to LLM with DSA expert prompt
   - Streamed response displayed to user

## Running the App

```bash
# Install dependencies
pip install streamlit langchain-ollama langchain-chroma pypdf pandas

# Ensure Ollama is running with required models
ollama pull llama3.2:latest
ollama pull mxbai-embed-large

# Run the Streamlit app
streamlit run app.py
```

## License

MIT
