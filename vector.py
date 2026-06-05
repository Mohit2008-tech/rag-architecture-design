from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
from pypdf import PdfReader


def read_pdf_to_dataframe(pdf_path: str) -> pd.DataFrame:
    """
    Read a PDF file and convert its content to a DataFrame.
    Each page becomes a row with page number and text content.
    """
    reader = PdfReader(pdf_path)
    
    data = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        data.append({
            "page_number": page_num,
            "content": text,
            "char_count": len(text) if text else 0
        })
    
    df = pd.DataFrame(data)
    return df


# Initialize embeddings and vector store at module level
pdf_path = "sorting_techniques_arrays.pdf"
embeddings = OllamaEmbeddings(model='mxbai-embed-large')
db_location = "./chroma_langchain_db"

add_documents = not os.path.exists(db_location)

# Process PDF and create documents if needed
if add_documents and os.path.exists(pdf_path):
    df = read_pdf_to_dataframe(pdf_path)
    documents = []
    ids = []

    for i, row in df.iterrows():
        document = Document(
            page_content=row["content"],
            metadata={"page_number": row["page_number"], "source": pdf_path}
        )
        documents.append(document)
        ids.append(str(i))

# Create or load the Chroma vector store
vector_store = Chroma(
    collection_name="sorting_techniques",
    persist_directory=db_location,
    embedding_function=embeddings
)

# Add documents if this is a new database
if add_documents and os.path.exists(pdf_path):
    vector_store.add_documents(documents=documents, ids=ids)
    print(f"Added {len(documents)} documents to the vector store")

# Create retriever (importable by other modules)
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)


def get_docs_with_scores(query: str, k: int = 5):
    """Retrieve documents with similarity scores."""
    results = vector_store.similarity_search_with_score(query, k=k)
    return results


if __name__ == "__main__":
    # Test search
    query = "What is bubble sort?"
    print(f"Searching for: '{query}'")
    results = retriever.invoke(query)
    
    for i, doc in enumerate(results, 1):
        print(f"\n--- Result {i} (Page {doc.metadata['page_number']}) ---")
        print(doc.page_content[:500] + "..." if len(doc.page_content) > 500 else doc.page_content)


