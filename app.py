import streamlit as st
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(page_title="RAG PDF Assistant", layout="centered")

st.title("📚 RAG PDF Chat Assistant (FAISS + Gemini)")

# ---------------------------
# Upload PDF
# ---------------------------
uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

vectorstore = None

if uploaded_file:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        file_path = tmp.name

    st.success("PDF uploaded successfully!")

    # Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()

    # Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    # Embeddings (FREE)
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # FAISS DB (in-memory per upload)
    vectorstore = FAISS.from_documents(chunks, embedding_model)

    st.success("Vector DB created successfully!")

# ---------------------------
# Chat Section
# ---------------------------
if vectorstore:

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
    )

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Answer ONLY from context. If not found say: I could not find the answer in the document."),
        ("human",
         "Context:\n{context}\n\nQuestion:\n{question}")
    ])

    query = st.text_input("Ask a question from PDF")

    if query:

        docs = retriever.invoke(query)

        context = "\n\n".join([d.page_content for d in docs])

        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        response = llm.invoke(final_prompt)

        st.subheader("🧠 Answer")
        st.write(response.content)