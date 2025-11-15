"""
Main pipeline for document ingestion, chunking, metadata creation, embedding, and storage in a vector database using LangChain and MiniLM.

Workflow:
1. Load PDF document from Data/ directory
2. Combine all pages into a single Document with custom metadata
3. Chunk the single Document into meaningful sections
4. Enrich metadata for each chunk (source, chunk_index, section, summary, tags)
5. Generate MiniLM embeddings for each chunk
6. Store chunks, embeddings, and metadata in ChromaDB vector store
7. (Optional) Build FAISS index for fast similarity search
8. Validate ingestion and retrieval

Metadata Schema:
- source: Filename of the original document
- pages: Number of pages in the PDF
- Author: "Bhanu Venkat Srikakulapu"
- Title: "Resume"
- created_date: "2024-06-15"
- chunk_index: Integer index of the chunk within the document
- section: Section title or label (currently "Unknown")
- summary: Brief summary (first 150 characters)
- tags: String of relevant tags (e.g., "Resume, Data Science, PDF")
"""

import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

# 1. Load PDF document and combine all pages into a single Document
pdf_path = os.path.join("Data", "Bhanu_VenkatSrikakulapu._Resume.pdf")
loader = PyPDFLoader(pdf_path)
pages = loader.load()  # List of Document objects, one per page

full_text = "\n\n".join([page.page_content for page in pages])
doc = Document(
    page_content=full_text,
    metadata={
        "source": os.path.basename(pdf_path),
        "pages": len(pages),
        "Author": "Bhanu Venkat Srikakulapu",
        "Title": "Resume",
        "created_date": "2024-06-15"
    }
)

# 2. Chunk the single Document into sections
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents([doc])

# 3. Enrich metadata for each chunk
for i, chunk in enumerate(chunks):
    chunk.metadata.update({
        "chunk_index": i,
        "section": "Unknown",
        "summary": chunk.page_content[:150] + "...",
        "tags": "Resume, Data Science, PDF"
    })

# 4. Define MiniLM embedding class for LangChain
class MiniLMEmbeddings(Embeddings):
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    def embed_documents(self, texts):
        return self.model.encode(texts, batch_size=32, show_progress_bar=True).tolist()
    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

# 5. Store chunks and metadata in ChromaDB vector store
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=MiniLMEmbeddings()
)

# 6. Generate embeddings for all chunks for FAISS indexing
minilm_embedder = MiniLMEmbeddings()
embeddings = minilm_embedder.embed_documents([chunk.page_content for chunk in chunks])
embeddings_np = np.array(embeddings, dtype=np.float32)

# 7. Build FAISS index (L2 distance)
faiss_index = faiss.IndexFlatL2(embeddings_np.shape[1])
faiss_index.add(embeddings_np)

# (Standalone ChromaDB/FAISS retrieval code removed; see rag_answer and rag_answer_ollama for integrated retrieval and display)

# Example usage:
query = "What is the LinkedIn URL of Bhanu Venkat Srikakulapu?"

# --- Open-source LLM integration for RAG ---
import requests

def rag_answer_ollama(query, vectorstore, faiss_index, chunks, minilm_embedder, top_k=1, ollama_url="http://localhost:11434/api/generate", model="llama3"):
    """
    Retrieves relevant chunks and generates an answer using Llama 3.1 via Ollama.
    Only prints the LLM answer.
    """
    # Retrieve context
    results = vectorstore.similarity_search(query, k=top_k)
    context = "\n\n".join([r.page_content for r in results])

    # Build prompt
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

    # Call Ollama API
    response = requests.post(
        ollama_url,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False
        }
    )
    if response.status_code == 200:
        answer = response.json().get("response", "")
        print("\n--- RAG Llama 3.1 (Ollama) Answer ---")
        print(answer)
        print("-" * 40)
    else:
        print("Ollama API call failed:", response.text)

# Example RAG usage:
rag_answer_ollama(
    "What is the B.Tech College name that Bhanu Venkat Srikakulapu Studied? there is a details of education Section like :Education Bapatla Engineering College | Bapatla, India Bachelor of Science in Data Science",
    vectorstore,
    faiss_index,
    chunks,
    minilm_embedder,
    top_k=1
)
# End of pipeline
