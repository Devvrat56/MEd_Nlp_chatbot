"""
Pipeline Controller (LangChain Version)
=======================================
Orchestrates the full data pipeline:
Extraction -> Processing -> Embedding (Google API) -> FAISS Indexing (LangChain)
"""

import os
import yaml
from src.extraction.ocr import PDFExtractor
from src.processing.kb_builder import KnowledgeBaseBuilder
from src.processing.embedding import EmbeddingManager
from src.vector_db.faiss_store import FaissStore

class CancerPipeline:
    """Pipelines for indexing and retrieval."""
    
    def __init__(self, config_path="configs/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.extractor = PDFExtractor(self.config['paths']['extracted_json'])
        self.builder = KnowledgeBaseBuilder(
            input_folder=self.config['paths']['extracted_json'],
            chunk_size=self.config['chunking']['target_size'],
            overlap=self.config['chunking']['overlap']
        )
        self.embedding_manager = EmbeddingManager(self.config['models']['embedding'])
        self.vector_store = FaissStore(
            index_path=self.config['paths']['vector_store'],
            index_name=self.config['vector_db']['index_name']
        )

    def run_indexing(self, force_extract=False):
        """Run the full indexing pipeline."""
        print("\n🚀 Starting Full Indexing Pipeline (LangChain & Google AI)\n" + "="*50)
        
        # 1. Extraction
        if force_extract:
            print("\n📥 Stage 1: Extraction")
            self.extractor.process_folders(self.config['paths']['input_folders'])
        else:
            print("\n⏩ Stage 1: Skipping Extraction")

        # 2. Process & Chunk (Build KB structure)
        print("\n🏗️ Stage 2: Processing & Chunking")
        kb = self.builder.build()
        chunks = kb['chunks']
        
        if not chunks:
            print("  ❌ No chunks found to index.")
            return False

        # 3. Create Vector Store (Embedding + Indexing)
        # LangChain handles embedding generation during store creation
        print(f"\n🧠 Stage 3: Generating Google Embeddings & Building FAISS Store")
        self.vector_store.create_from_chunks(
            chunks=chunks, 
            embeddings_model=self.embedding_manager.get_embeddings_object()
        )
        
        # 4. Save
        print("\n💾 Stage 4: Saving Index")
        self.vector_store.save()
        
        print("\n✅ Indexing Complete!")
        return True
