# pdf-qna-rag
RAG based application to query and extract insights from PDF documents using LLM

This project is a Retrieval-Augemnted Generation(RAG) based application that allows users to upload PDF documents and interact with them using natural language queries.
The system retrieves relevant information from the document and generate accurate answers using LLM

Key Features
- Upload and process single or multiple PDF documents
- Automatic text extraction and intelligent chunking
- Dense embeddings using HuggingFace (MiniLM)
- Hybrid search (semantic + keyword using BM25)
- Pinecone vector database for scalable retrieval
- Namespace-based document isolation (multi-file handling)
- Duplicate chunk removal for cleaner context
- LLM-based reranking for improved relevance
- Context filtering to remove noisy/irrelevant chunks
- Query embedding + keyword encoding for better recall
- Session-based caching (avoid reprocessing same files)
- Chat history support for contextual Q&A
- Source attribution (page number + document reference)
- Strict prompt control to reduce hallucination
- Fallback handling when answer is not found
- Streamlit UI for interactive querying


🏗️ Tech Stack
Python
LangChain
Vector Database (Pinecone)
Groq LLM (llama-3.1-8b-instant)
Streamlit 


⚙️ How It Works
1. User uploads PDF documents
2. Text is extracted and split into overlapping chunks
3. Dense embeddings are generated for semantic search
4. BM25 encoder is trained for keyword-based search
5. Data is stored in Pinecone with namespace isolation
6. User asks a question
7. Hybrid search retrieves relevant chunks (dense + sparse)
8. Duplicate and low-quality chunks are filtered out
9. LLM reranks chunks to select the most relevant ones
10. Final context is constructed from top-ranked chunks
11. LLM generates an accurate, context-aware answer
12. Sources (page + document) are displayed


📂 Project Structure
app_v1.py
requirements.txt
README.md


▶️ How to Run
pip install -r requirements.txt
streamlit run app_v1.py


🎯 Use Cases
Document analysis
Knowledge extraction
Internal company document Q&A
Research assistance

