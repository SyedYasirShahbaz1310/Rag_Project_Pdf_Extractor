from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# ---------------------------
# EMBEDDINGS (FREE)
# ---------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------------------
# LOAD VECTOR STORE (FAISS)
# ---------------------------
vectorstore = FAISS.load_local(
    "faiss_db",
    embedding_model,
    allow_dangerous_deserialization=True
)

# ---------------------------
# RETRIEVER (MMR SAME)
# ---------------------------
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# ---------------------------
# LLM (GOOGLE GEMINI)
# ---------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite"
)

# ---------------------------
# PROMPT TEMPLATE
# ---------------------------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""
    ),
    (
        "human",
        """Context:
{context}

Question:
{question}
"""
    )
])

print("RAG system created")
print("Press 0 to exit")

# ---------------------------
# CHAT LOOP
# ---------------------------
while True:
    query = input("You: ")

    if query == "0":
        break

    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    final_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    response = llm.invoke(final_prompt)

    print(f"\nAI: {response.content}\n")