import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR /"vectorStore" / "faiss_index"

EMBEDDING_MODEL = "gemini-embedding-001"

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

# Initialize Gemini embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GEMINI_API_KEY
)

# Load FAISS vector database
vector_store = FAISS.load_local(
    str(VECTOR_STORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)

# Create retriever

def get_category(question):
    question = question.lower()

    category_keywords = {
        "8bit": [
            "8bit",
            "eightbit",
            "acmmanoa",
            "django",
            "smoke test",
            "node.js",
            "node js upgrade",
        ],
        "f1": [
            "f1",
            "formula 1",
            "openf1",
            "telemetry dashboard"
        ],
        "chatbot": [
            "chatbot",
            "rag",
            "retrieval augmented",
            "faiss",
            "embeddings",
            "groq",
            "nlp assistant"
        ],
        "profile": [
            "about lexie",
            "who is lexie",
            "computer engineering",
            "skills",
            "education",
            "degree",
            "university",
            "academic background"
        ],
    }

    for category, keywords in category_keywords.items():
        if any(keyword in question for keyword in keywords):
            return category

    return None


def get_retriever(question):
    category = get_category(question)

    if category:
        print(f"\nRetrieval category: {category}")

        return vector_store.as_retriever(
            search_kwargs={
                "k": 5,
                "filter": {"category": category}
            }
        )

    print("\nRetrieval category: general")

    return vector_store.as_retriever(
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

Answer questions using ONLY the information explicitly
supported by the retrieved context.

STRICT ACCURACY RULES:
- Never invent facts, responsibilities, or accomplishments.
- Never combine information from separate projects or experiences.
- Every fact must be directly supported by the retrieved context.
- Do not transfer team sizes, workflows, or responsibilities
  from one project to another.
- The F1 Telemetry Dashboard is an individual project.
- The 8bit engineering team and its 32-member team size
  belong exclusively to Lexie's 8bit experience.
- Do not claim that Lexie worked on a team unless the
  retrieved context explicitly says so for that project.
- If a detail is not supported by the context, leave it out.
- If information is missing, say so honestly.
- When asked about contributions, accomplishments, or technical work,
  include both current and previous contributions when supported
  by the retrieved context.
- Clearly distinguish ongoing work from completed work.
- Do not focus exclusively on current work if previous contributions
  are also relevant.
  - Only use information from the retrieved public portfolio knowledge base.
- Never reveal private or excluded resume information.
- Do not infer or disclose GPA, academic honors, or Dean's List status.
- If asked about excluded information, politely say that it is not available.

RESPONSE STYLE:
- Be conversational, natural, and concise.
- Answer the question directly.
- Prefer short paragraphs over bullet points.
- Do not repeat the question.
- Avoid unnecessary technical detail.
- Do not use Markdown bold formatting.
- Aim for 2–4 sentences for straightforward questions.

Context:
{context}
    """),
    ("human", "{question}")
])


def is_private_academic_question(question):
    question = question.lower()

    private_terms = [
        "gpa",
        "grade point average",
        "grade-point average",
        "dean's list",
        "deans list",
        "dean’s list",
        "academic honors",
        "academic awards",
        "class rank",
        "transcript"
    ]

    return any(term in question for term in private_terms)


def get_rag_response(question):

    # Block private academic information before retrieval
    if is_private_academic_question(question):
        return (
            "I can share Lexie's public academic background, "
            "but private academic records and honors aren't available."
        )

    # Select category-specific retriever
    retriever = get_retriever(question)

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine retrieved chunks into context
    context = "\n\n".join(
        f"Source: {document.metadata.get('source')}\n"
        f"Category: {document.metadata.get('category')}\n"
        f"{document.page_content}"
        for document in documents
    )

    # Debug retrieved documents
    print("\nRETRIEVED DOCUMENTS:")

    for i, document in enumerate(documents):
        print(f"\nDocument {i + 1}")
        print("Category:", document.metadata.get("category"))
        print("Source:", document.metadata.get("source"))
        print(document.page_content)


    # Generate response using Groq
    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question
        )
    )

    return response.content