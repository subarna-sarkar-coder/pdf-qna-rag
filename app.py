import streamlit as st
import os
import uuid
from dotenv import load_dotenv

# LangChain (latest modular imports)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Pinecone
from pinecone import Pinecone, ServerlessSpec

# Groq (LangChain wrapper)
from langchain_groq import ChatGroq

# -------------------------------
# Load ENV
# -------------------------------
load_dotenv()

os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")

# -------------------------------
# UI
# -------------------------------
st.set_page_config(page_title="AI Document Assistant")
st.title("📄 AI Document Assistant (RAG + Memory + Multi-PDF)")

# -------------------------------
# API Key Input
# -------------------------------
api_key = st.text_input("Enter Groq API Key", type="password")

# -------------------------------
# Initialize Pinecone
# -------------------------------
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

INDEX_NAME = "rag-doc-assistant"

if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(INDEX_NAME)

# -------------------------------
# Embeddings
# -------------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# Session Memory (Auto)
# -------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------
# Upload PDFs
# -------------------------------
uploaded_files = st.file_uploader(
    "Upload PDF(s)",
    type="pdf",
    accept_multiple_files=True
)

# -------------------------------
# Process Documents
# -------------------------------
if uploaded_files:

    all_chunks = []

    for uploaded_file in uploaded_files:
        file_path = uploaded_file.name

        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)
        all_chunks.extend(chunks)

    # Create embeddings
    texts = [chunk.page_content for chunk in all_chunks]
    embeddings = embedding_model.embed_documents(texts)

    vectors = []

    for i, text in enumerate(texts):
        vectors.append({
            "id": str(uuid.uuid4()),
            "values": embeddings[i],
            "metadata": {
                "text": text,
                "page": all_chunks[i].metadata.get("page", 0),
                "source": all_chunks[i].metadata.get("source", "unknown")
            }
        })

    index.upsert(vectors)

    st.success("✅ Documents indexed successfully!")

# -------------------------------
# Ask Question
# -------------------------------
query = st.text_input("Ask a question")

if query and api_key:

    # Initialize LLM (ChatGroq)
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.1-8b-instant"
    )

    # Embed query
    query_embedding = embedding_model.embed_query(query)

    # Retrieve from Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=5,
        include_metadata=True
    )

    retrieved_docs = [
        match["metadata"]["text"] for match in results["matches"]
    ]

    # Combine context
    context = "\n\n".join(retrieved_docs)

    # Get memory
    history_text = "\n".join(st.session_state.chat_history[-3:])

    # Prompt
    prompt = f"""
You are a helpful assistant.

Use ONLY the provided context.
If answer not found, say "Not available in document".

Previous conversation:
{history_text}

Context:
{context}

Question:
{query}
"""

    # LLM call
    response = llm.invoke(prompt)
    answer = response.content

    # Save history
    st.session_state.chat_history.append(
        f"Q: {query}\nA: {answer}"
    )

    # Display answer
    st.write("### 💡 Answer")
    st.write(answer)

    # Display sources
    st.write("### 📚 Sources")
    for doc in retrieved_docs:
        st.write("-", doc[:200])

    # Display chat history
    st.write("### 🧠 Chat History")
    for chat in st.session_state.chat_history:
        st.write(chat)

elif query and not api_key:
    st.warning("Please enter Groq API key")