"""
Embedding Module (LangChain & Google AI Version)
===============================================
Generates vector representations of text chunks using 
Google's Generative AI Embedding API via LangChain.
"""

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

class EmbeddingManager:
    """Handles text embedding generation using Google's API."""
    
    def __init__(self, model_name="models/text-embedding-004", api_key=None):
        # Configure Google Embeddings
        resolved_key = api_key or os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
        if not resolved_key:
            print("  ⚠️  WARNING: No Google API key found for embeddings.")
            
        print(f"  🧠 Initializing Google Embedding Model: {model_name}")
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=model_name,
            google_api_key=resolved_key
        )

    def get_embeddings_object(self):
        """Return the LangChain embeddings object for use in vector stores."""
        return self.embeddings

    def embed_text(self, text):
        """Generate embedding for a single string."""
        return self.embeddings.embed_query(text)

    def embed_batch(self, texts):
        """Generate embeddings for a list of strings."""
        return self.embeddings.embed_documents(texts)
