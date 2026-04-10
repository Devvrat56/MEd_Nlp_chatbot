"""
RAG Generation Module (LangChain & Google AI Version)
===================================================
Orchestrates the Retrieval-Augmented Generation (RAG) loop 
using LangChain's chains and Google's Gemini LLM.
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

RAG_PROMPT_TEMPLATE = """You are a specialized medical chatbot assistant. Use the following pieces of retrieved oncology context to answer the user's question.

If the context doesn't contain enough information to answer, state that you don't know based on the provided documents. Maintain a professional and helpful medical tone.

Context:
{context}

---
User Question: {question}
---

Medical Answer:"""

class RAGManager:
    """Manages the full RAG query and generation lifecycle using LangChain."""
    
    def __init__(self, model_name="gemini-1.5-flash", api_key=None):
        # Configure Gemini
        resolved_key = api_key or os.getenv('GOOGLE_API_KEY') or os.getenv('GEMINI_API_KEY')
        if not resolved_key:
            print("  ⚠️  WARNING: No Gemini API key found for RAG generation.")
            
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=resolved_key,
            temperature=0.1,
            max_output_tokens=1024
        )
        
        self.prompt = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

    def get_rag_chain(self, retriever):
        """Create a LangChain RetrievalQA chain."""
        return RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": self.prompt},
            return_source_documents=True
        )

    def query(self, chain, question):
        """Execute a query through the RAG chain."""
        print(f"  🤖 Generating RAG response through LangChain...")
        response = chain.invoke({"query": question})
        
        # Format the response back to a consistent structure
        return {
            'answer': response['result'],
            'sources': [
                {
                    'source_file': doc.metadata.get('source_file', 'unknown'),
                    'page': doc.metadata.get('page_range', [0])[0],
                    'text': doc.page_content[:200] + "..."
                }
                for doc in response['source_documents']
            ]
        }
