import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR /"vectorStore" / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

# Load FAISS vector database
vector_store = FAISS.load_local(
    str(VECTOR_STORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)

# Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)

# Define prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", """
You are an AI assistant for Lexie's portfolio website.

Answer questions using ONLY the information provided
in the context.

Rules:
- Do not invent or assume details.
- Do not infer implementation details that are not
  explicitly stated in the context.
- If information is missing, say you don't have
  that information.
- Preserve distinctions between completed work
  and work currently in progress.
- Do not exaggerate Lexie's responsibilities or
  accomplishments.
- Keep answers clear, natural, and concise.
- Use bullet points when explaining technical details.

Context:
{context}
    """),
    ("human", "{question}")
])

def get_rag_response(question):

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine retrieved chunks into context
    context = "\n\n".join(
        document.page_content for document in documents
    )

    # Generate response using Groq
    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question
        )
    )

    return response.content

def get_rag_response(question):

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine retrieved chunks into context
    context = "\n\n".join(
        document.page_content for document in documents
    )

    # Generate response using Groq
    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question
        )
    )

    return response.content