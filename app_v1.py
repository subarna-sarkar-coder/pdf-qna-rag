import streamlit as st
import os
import uuid
import hashlib
from dotenv import load_dotenv
import time

# LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Pinecone
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder

# LLM
from langchain_groq import ChatGroq

# -------------------------------
# Load ENV
# -------------------------------
load_dotenv()
os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")
# -------------------------------
# UI Setup
# -------------------------------
st.set_page_config(page_title="AI Document Assistant")
st.title("📄 AI Document Assistant")


def safe_llm_call(prompt):
   
    for attempt in range(3):
        try:
              return llm.invoke(prompt)
        except Exception as e:
            st.warning(f"Retrying LLM call {attempt+1}...")
            time.sleep(1.5)
            # return llm.invoke(prompt)
    st.error("LLM Call Failed after 3 retires")
    st.stop()

# -------------------------------
# Session State
# -------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "docs_processed" not in st.session_state:
    st.session_state.docs_processed = False

if "last_uploaded_hash" not in st.session_state:
    st.session_state.last_uploaded_hash = None

if "namespace" not in st.session_state:
    st.session_state.namespace = None

# -------------------------------
# Helper: Generate file hash
# -------------------------------
def get_file_hash(files):
    hasher = hashlib.md5()
    for file in files:
        hasher.update(file.getvalue())
    return hasher.hexdigest()

# -------------------------------
# Step 1: API Key
# -------------------------------
api_key = st.text_input("Enter Groq API Key", type="password")

if api_key:

    try:
        llm = ChatGroq(
            groq_api_key=api_key,
            model_name="llama-3.1-8b-instant"
        )

        st.success("✅ API Key accepted")

        # -------------------------------
        # Pinecone Setup
        # -------------------------------
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

        INDEX_NAME = "rag-doc-assistant1"

        if INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                name=INDEX_NAME,
                dimension=384,
                metric="dotproduct",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )

        index = pc.Index(INDEX_NAME)

        # -------------------------------
        # Embeddings
        # -------------------------------
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        if "bm25" not in st.session_state:
            st.session_state.bm25 = BM25Encoder()

        bm25 = st.session_state.bm25
        # -------------------------------
        # Step 2: Upload PDFs
        # -------------------------------
        uploaded_files = st.file_uploader(
            "Upload PDF(s)",
            type="pdf",
            accept_multiple_files=True
        )

        if uploaded_files:

            current_hash = get_file_hash(uploaded_files)

            # -------------------------------
            # Check Cache
            # -------------------------------
            if st.session_state.last_uploaded_hash == current_hash:
                st.info("⚡ Using cached embeddings")
                st.session_state.docs_processed = True

            else:
                st.info("📄 Processing new documents...")

                all_chunks = []

                for uploaded_file in uploaded_files:
                    file_path = uploaded_file.name

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.read())

                    loader = PyPDFLoader(file_path)
                    documents = loader.load()

                    splitter = RecursiveCharacterTextSplitter(
                        chunk_size=400,
                        chunk_overlap=50
                    )

                    chunks = splitter.split_documents(documents)
                    for chunk in chunks:
                        chunk.metadata["source"]=uploaded_file.name
                        chunk.metadata["page"]=chunk.metadata.get("page",0)
                    all_chunks.extend(chunks)

                # -------------------------------
                # Embeddings
                # -------------------------------
                texts = [chunk.page_content for chunk in all_chunks]
                bm25.fit(texts)
                st.session_state.bm25=bm25
                embeddings = embedding_model.embed_documents(texts)

                vectors = []
                
                for i, text in enumerate(texts):
                    sparse_vector=bm25.encode_documents([text])[0]
                    vectors.append({
                        "id": f"{current_hash}_{i}",
                        "values": embeddings[i],
                        "sparse_values": sparse_vector,
                        "metadata": {
                            "text": text,
                            "page": all_chunks[i].metadata.get("page", 0),
                            "source": all_chunks[i].metadata.get("source", "unknown")
                        }
                    })

                # -------------------------------
                # Store in Pinecone
                # -------------------------------
                namespace = current_hash
                index.upsert(vectors, namespace=namespace)

                # Update session cache
                st.session_state.last_uploaded_hash = current_hash
                st.session_state.namespace = namespace
                st.session_state.docs_processed = True

                st.success("✅ Documents processed & cached!")

        # -------------------------------
        # Step 3: Ask Question
        # -------------------------------
        if st.session_state.docs_processed:

            query = st.text_input("Ask a question")

            # if query and "last_query" not in st.session_state:
            #     st.session_state.last_query = ""

            # if query and query != st.session_state.last_query:
            if query:

                st.session_state.last_query = query  # prevent rerun loop
                original_query=query
                # Rewrite query before embedding
                # query = f"From the document, answer this clearly: {query}"
                # sparse_query=bm25.encode_queries([query])[0]
                bm25=st.session_state.get("bm25")

                if bm25 is None:
                    st.error("BM25 is not initialized. Upload documents again")
                    st.stop()
                
                sparse_query=bm25.encode_queries([original_query])[0]

                query_embedding = embedding_model.embed_query(original_query)

                results = index.query(
                    vector=query_embedding,
                    sparse_vector=sparse_query,
                    top_k=20,
                    include_metadata=True,
                    namespace=st.session_state.namespace
                )
                sorted_matches = sorted(results["matches"], key=lambda x: x["score"], reverse=True)
                retrieved_docs=[]
                sources=[]

                
                for match in sorted_matches:
                    if match["score"] < 0.50:
                        continue    
                    st.write("----")
                    st.write("Score:", match["score"])
                    st.write("Text:", match["metadata"]["text"][:200])
                    meta = match["metadata"]
                    retrieved_docs.append({
                        "text": meta["text"],
                        "source": meta["source"],
                        "page": meta["page"]
                    })
                # -------------------------------
                # ✅ REMOVE DUPLICATES
                # -------------------------------
                unique_docs = []
                unique_sources = []
                seen = set()

                for doc in retrieved_docs:
                    if doc["text"] not in seen:
                        unique_docs.append(doc)
                        seen.add(doc["text"])

                retrieved_docs = unique_docs
                # sources = unique_sources
                
                # -------------------------------
                # 🔥 RERANKING STEP
                # -------------------------------

                candidate_chunks = retrieved_docs[:15]

                formatted_chunks = ""
                for i, chunk in enumerate(candidate_chunks):
                    formatted_chunks += f"{i+1}. {chunk['text']}\n\n"

                rerank_prompt = f"""
                You are a retrieval expert.

                Your task is to select the most frelevant chunks that BEST directly answer the question.

                Rules:
                - Prefer chunks that explicitly contain the answer
                - If the question requires multiple piece of information then only select multiple chunks
                - Ignore generic or background information
                - Focus on precise definitions or explanations
                - Do NOT select chunks just because they are similar
                - Avoid selecting irrelevant chunks
                - Do Not miss important parts of answer

                Question:
                {original_query}

                Chunks:
                {formatted_chunks}

                Return ONLY the numbers of the best 5 chunks (example: 2,5)
                """

                rerank_response = safe_llm_call(rerank_prompt)
                time.sleep(2)
                selected_indices = rerank_response.content

                # fallback safety
                try:
                    indices = [int(i.strip())-1 for i in selected_indices.split(",")]
                    best_chunks = [candidate_chunks[i] for i in indices if i < len(candidate_chunks)]
                except:
                    best_chunks = candidate_chunks[:2]

                context = ""
                for i, chunk in enumerate(best_chunks):
                    context += f"""
                        [Chunk {i+1}]
                        Content:
                        {chunk['text']}
                        """

                history_text = "\n".join(st.session_state.chat_history[-3:])

                prompt = f"""
                You are a helpful  precise document assistant.

                You are given multiple chunks. Follow these rules STRICTLY:

                Rules:
                1. Identify which chunk directly answers the question
                2. Use ONLY that chunk for answering
                3. Ignore chunks that are related but not answering the question
                4. Do NOT include unrelated information
                5. If multiple chunks contain SAME concept, you may combine
                6. If answer is unclear, say: "Answer not found in document"

                Context:
                {context}

                Question:
                {query}
                """

                

                response = safe_llm_call(prompt)
                answer = response.content

                # Save history
                st.session_state.chat_history.append(
                    f"Q: {query}\nA: {answer}"
                )

                # Display
                st.write("### 💡 Answer")
                st.write(answer)

                st.write("### 📚 Sources")
                for i, chunk in enumerate(best_chunks):
                    st.write(f"{i+1}. {chunk['source']} (Page {chunk['page']})")
                
                st.write("### 🧠 Chat History")
                for chat in st.session_state.chat_history:
                    st.write(chat)

    except Exception as e:
        # st.error("❌ Invalid API Key or error occurred")
        st.error(f"❌ ERROR: {str(e)}")

else:
    st.info("🔑 Please enter Groq API key to start")
