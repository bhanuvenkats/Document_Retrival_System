# Document Retrieval System

This project demonstrates a complete pipeline for ingesting, chunking, embedding, and storing documents in a vector database, enabling efficient semantic search and retrieval. The main implementation is in `main.py`.

---

## Workflow Overview

1. **Load PDF Document**
   - The pipeline loads a PDF file from the `Data/` directory using `PyPDFLoader`.

2. **Chunk Document**
   - The document is split into manageable text chunks using `RecursiveCharacterTextSplitter`.
   - Each chunk is designed to preserve context and improve retrieval quality.

3. **Generate Metadata**
   - Each chunk is enriched with metadata:
     - `source`: Path to the original document
     - `chunk_index`: Index of the chunk
     - `section`: Section label (currently "Unknown")
     - `summary`: First 150 characters of the chunk
     - `tags`: String of relevant tags

4. **Generate Embeddings**
   - The MiniLM model (`all-MiniLM-L6-v2`) from `sentence-transformers` is used to generate semantic embeddings for each chunk.
   - Embeddings capture the meaning of the text in high-dimensional space.

5. **Store in ChromaDB Vector Store**
   - Chunks, embeddings, and metadata are stored in ChromaDB, a vector database.
   - This enables semantic search and contextual retrieval.

6. **Build FAISS Index (Optional)**
   - Embeddings are also indexed using FAISS for fast similarity search.
   - FAISS allows efficient retrieval of similar chunks based on vector distance.

7. **Semantic Search and Retrieval**
   - Example queries demonstrate how to retrieve the most relevant chunks using both ChromaDB and FAISS.

---

## main.py Code Explanation

```python
# 1. Load PDF document
pdf_path = os.path.join("Data", "Bhanu_VenkatSrikakulapu._Resume.pdf")
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# 2. Chunk document into sections
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(documents)

# 3. Generate metadata for each chunk
for i, chunk in enumerate(chunks):
    chunk.metadata = {
        "source": pdf_path,
        "chunk_index": i,
        "section": "Unknown",
        "summary": chunk.page_content[:150] + "...",
        "tags": "Resume, Data Science, PDF"
    }

# 4. Define MiniLM embedding class
class MiniLMEmbeddings(Embeddings):
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
    def embed_documents(self, texts):
        return self.model.encode(texts, batch_size=32, show_progress_bar=True).tolist()
    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

# 5. Store chunks and metadata in ChromaDB
vectorstore = Chroma.from_documents(documents=chunks, embedding=MiniLMEmbeddings())

# 6. Generate embeddings for FAISS
minilm_embedder = MiniLMEmbeddings()
embeddings = minilm_embedder.embed_documents([chunk.page_content for chunk in chunks])
embeddings_np = np.array(embeddings, dtype=np.float32)

# 7. Build FAISS index
faiss_index = faiss.IndexFlatL2(embeddings_np.shape[1])
faiss_index.add(embeddings_np)

# 8. Semantic search using ChromaDB
query = "Data Scientist SQL Python"
results = vectorstore.similarity_search(query, k=3)
for result in results:
    print("Chunk index:", result.metadata["chunk_index"])
    print("Section:", result.metadata["section"])
    print("Summary:", result.metadata["summary"])
    print("---")

# 9. Similarity search using FAISS
query_embedding = np.array(minilm_embedder.embed_query(query), dtype=np.float32).reshape(1, -1)
k = 3
distances, indices = faiss_index.search(query_embedding, k)
for idx in indices[0]:
    print(f"Chunk {idx}:")
    print(chunks[idx].page_content)
    print("Metadata:", chunks[idx].metadata)
    print("-" * 40)
```

---

## How Semantic Search Works

- **Query Embedding:** The user's query is converted into an embedding using the same MiniLM model.
- **Similarity Search:** The query embedding is compared to all stored chunk embeddings using vector distance (L2).
- **Indexing:** FAISS and ChromaDB use internal indexes to make this search fast and scalable.
- **Retrieval:** The most similar chunks are returned, along with their text and metadata.

---

## Best Practices

- Always store text, embeddings, and metadata in the vector database for robust retrieval.
- Use semantic search to find relevant information based on meaning, not just keywords.
- Indexing enables fast search even with large document collections.

---

## Requirements

- Python 3.8+
- `sentence-transformers`
- `faiss-cpu`
- `langchain-community`
- `langchain`

Install dependencies:
```bash
pip install sentence-transformers faiss-cpu langchain-community langchain
```

---

## References

- [LangChain Documentation](https://python.langchain.com/)
- [SentenceTransformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [ChromaDB](https://docs.trychroma.com/)



The full workflow for document chunking, embedding generation, metadata creation, and storage in a vector database (ChromaDB) with MiniLM embeddings and FAISS indexing has been implemented in Document_Retrival_System/main.py.

- The pipeline loads your PDF, splits it into chunks, attaches metadata, generates MiniLM embeddings, stores everything in ChromaDB, and builds a FAISS index for fast similarity search.
- Both semantic search (ChromaDB) and vector similarity search (FAISS) are demonstrated with example queries.
- This implementation follows best practices for robust, meaningful retrieval: storing text, embeddings, index, and metadata in the vector database.

Your main.py is now ready for advanced document retrieval and search tasks.