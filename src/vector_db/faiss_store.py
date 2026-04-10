"""
FAISS Vector Store Module (LangChain Version)
============================================
Manages the FAISS index using LangChain's optimized wrapper.
Handles persistence and similarity search with metadata support.
"""

import os
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

class FaissStore:
    """FAISS-based vector database manager using LangChain."""
    
    def __init__(self, index_path="data/vector_store", index_name="cancer_index_faiss"):
        self.index_path = index_path
        self.index_name = index_name
        self.vector_db = None

    def create_from_chunks(self, chunks, embeddings_model):
        """Create a new FAISS index from text chunks."""
        documents = [
            Document(
                page_content=chunk['text'],
                metadata={
                    'source_file': chunk.get('source_file', 'unknown'),
                    'category': chunk.get('category', 'unknown'),
                    'page_range': chunk.get('page_range', [0]),
                    'section_title': chunk.get('section_title', 'General'),
                    'chunk_id': chunk.get('chunk_id', 'unknown')
                }
            ) for chunk in chunks
        ]
        
        print(f"  📊 Creating FAISS index from {len(documents)} documents...")
        self.vector_db = FAISS.from_documents(documents, embeddings_model)
        print(f"  ✅ Index created successfully.")

    def save(self):
        """Persist the vector store to disk."""
        if self.vector_db:
            self.vector_db.save_local(
                folder_path=self.index_path, 
                index_name=self.index_name
            )
            print(f"  💾 Vector store saved to {self.index_path}")
        else:
            print("  ⚠️ No vector store to save.")

    def load(self, embeddings_model):
        """Load the vector store from disk."""
        index_file = os.path.join(self.index_path, f"{self.index_name}.faiss")
        if not os.path.exists(index_file):
            print(f"  ❌ Index file not found: {index_file}")
            return False

        print(f"  📂 Loading FAISS index from {self.index_path}...")
        self.vector_db = FAISS.load_local(
            folder_path=self.index_path, 
            embeddings=embeddings_model,
            index_name=self.index_name,
            allow_dangerous_deserialization=True  # Required for loading local pickles
        )
        return True

    def as_retriever(self, search_kwargs=None):
        """Return the vector store as a LangChain retriever."""
        if not self.vector_db:
            return None
        return self.vector_db.as_retriever(search_kwargs=search_kwargs or {"k": 5})

    def search(self, query, k=5):
        """Standard similarity search."""
        if not self.vector_db:
            return []
        return self.vector_db.similarity_search(query, k=k)
