
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR / "vectorStore" / "faiss_index"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def test_retrieval():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 5}
    )

    questions = [
    "What Node.js upgrades has Lexie completed at 8bit?"
]

    for question in questions:

        print(f"\n{'=' * 60}")
        print(f"QUESTION: {question}")
        print("=" * 60)

        results = retriever.invoke(question)

        for i, document in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print(document.page_content)
            print("Source:", document.metadata.get("source"))


if __name__ == "__main__":
    test_retrieval()

