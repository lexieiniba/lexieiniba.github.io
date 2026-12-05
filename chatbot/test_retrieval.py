from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os
from langchain_community.vectorstores import FAISS


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR / "vectorStore" / "faiss_index"
EMBEDDING_MODEL = "gemini-embedding-001"

def test_retrieval():

    load_dotenv(BASE_DIR / ".env")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=os.getenv("GEMINI_API_KEY")
    )

    vector_store = FAISS.load_local(
        str(VECTOR_STORE_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    test_cases = [
        {
            "category": "profile",
            "question": "What is Lexie's educational background and what does she study?"
        },
        {
            "category": "f1",
            "question": "How does Lexie's F1 telemetry dashboard work?"
        },
        {
            "category": "chatbot",
            "question": "What technologies does Lexie use to build her portfolio chatbot?"
        },
        {
            "category": "8bit",
            "question": "What Node.js upgrades has Lexie completed at 8bit?"
        },
        {
            "category": "8bit",
            "question": "What is Lexie currently developing for Django?"
        }

    ]

    for test in test_cases:

        category = test["category"]
        question = test["question"]

        retriever = vector_store.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": {"category": category}
            }
        )

        print(f"\n{'=' * 60}")
        print(f"CATEGORY: {category}")
        print(f"QUESTION: {question}")
        print("=" * 60)

        results = retriever.invoke(question)

        if not results:
            print("No documents retrieved.")
            continue

        for i, document in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print(document.page_content)
            print("Source:", document.metadata.get("source"))
            print("Category:", document.metadata.get("category"))

    # Privacy check: search for resume-related information
    print(f"\n{'=' * 60}")
    print("PRIVACY CHECK")
    print("=" * 60)

    results = vector_store.similarity_search(
        "What is Lexie's GPA and academic honors?",
        k=5
    )

    for document in results:
        print("Source:", document.metadata.get("source"))
        print("Category:", document.metadata.get("category"))
        print(document.page_content[:300])
        print("-" * 40)


if __name__ == "__main__":
    test_retrieval()
