#!/usr/bin/env python3
"""
Cancer Chatbot - Main Entry Point (LangChain Version)
=====================================================
CLI to index medical documents or query the RAG system.
"""

import argparse
import sys
import os

# Ensure the src directory is in the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import CancerPipeline
from src.generation.llm import RAGManager

def main():
    parser = argparse.ArgumentParser(description="Cancer Chatbot RAG System (LangChain & Google AI)")
    parser.add_argument("--index", action="store_true", help="Run the full indexing pipeline")
    parser.add_argument("--force", action="store_true", help="Force re-extraction of PDFs")
    parser.add_argument("--query", type=str, help="Query the medical chatbot")
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved chunks")
    
    args = parser.parse_args()
    
    if not args.index and not args.query:
        parser.print_help()
        return

    pipeline = CancerPipeline()

    if args.index:
        pipeline.run_indexing(force_extract=args.force)

    if args.query:
        print(f"\n🔍 Querying (LangChain & Google AI): {args.query}")
        
        # 1. Load Vector Store
        if not pipeline.vector_store.load(pipeline.embedding_manager.get_embeddings_object()):
            print("  ❌ Could not load FAISS index. Please run with --index first.")
            return

        # 2. Setup RAG Chain
        rag_manager = RAGManager(model_name=pipeline.config['models']['llm'])
        retriever = pipeline.vector_store.as_retriever(search_kwargs={"k": args.top_k})
        
        if not retriever:
            print("  ❌ Could not initialize retriever.")
            return

        chain = rag_manager.get_rag_chain(retriever)
        
        # 3. Generate Response
        response = rag_manager.query(chain, args.query)
        
        print("\n" + "="*60)
        print("🤖 CANCER CHATBOT RESPONSE")
        print("="*60)
        print(response['answer'])
        print("\n" + "="*60)
        print("📚 SOURCES")
        for i, src in enumerate(response['sources']):
            print(f"  [{i+1}] {src['source_file']} (Page {src['page']})")
        print("="*60 + "\n")

if __name__ == "__main__":
    main()
