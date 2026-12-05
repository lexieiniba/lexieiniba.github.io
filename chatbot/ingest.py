from pathlib import Path
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS


# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTOR_STORE_PATH = BASE_DIR / "vectorStore" / "faiss_index"

# Load environment variables
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Embedding model
EMBEDDING_MODEL = "gemini-embedding-001"

# Knowledge sources
MARKDOWN_FILES = [
    DATA_DIR / "profile.md",
    DATA_DIR / "f1_dashboard.md",
    DATA_DIR / "chatbot.md",
    DATA_DIR / "8bit_experience.md"
]


def load_documents():
    documents = []

    category_map = {
        "profile.md": "profile",
        "f1_dashboard.md": "f1",
        "chatbot.md": "chatbot",
        "8bit_experience.md": "8bit"
    }

    for markdown_path in MARKDOWN_FILES:
        if not markdown_path.exists():
            raise FileNotFoundError(
                f"Markdown file not found: {markdown_path}"
            )

        print(f"Loading Markdown: {markdown_path.name}")

        loader = TextLoader(
            str(markdown_path),
            encoding="utf-8"
        )

        loaded_docs = loader.load()

        category = category_map[markdown_path.name]

        for doc in loaded_docs:
            doc.metadata["category"] = category

        documents.extend(loaded_docs)

    print(f"\nLoaded {len(documents)} document(s).")

    return documents


def ingest_documents():

    # Load source documents
    documents = load_documents()

    # Split documents into chunks
    print("\nSplitting documents into chunks...")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # Generate Gemini embeddings
    print("\nGenerating Gemini embeddings...")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY
    )

    # Create FAISS vector store
    print("\nCreating FAISS vector store...")

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Save vector store
    VECTOR_STORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_store.save_local(str(VECTOR_STORE_PATH))

    print("\nIngestion complete!")
    print(f"Total chunks: {len(chunks)}")
    print(f"Vector store saved to: {VECTOR_STORE_PATH}")


if __name__ == "__main__":
    ingest_documents()
