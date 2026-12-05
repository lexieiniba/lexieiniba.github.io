import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


BASE_DIR = Path(__file__).resolve().parent
VECTOR_STORE_PATH = BASE_DIR / "vectorStore" / "faiss_index"

EMBEDDING_MODEL = "gemini-embedding-001"

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment.")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in environment.")


# Gemini Embeddings and FAISS

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=GEMINI_API_KEY
)

vector_store = FAISS.load_local(
    str(VECTOR_STORE_PATH),
    embeddings,
    allow_dangerous_deserialization=True
)


# Groq LLM

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0,
    api_key=GROQ_API_KEY
)

# Intent Classification


class IntentResult(BaseModel):
    action: Literal[
        "projects",
        "f1-project",
        "chatbot-project",
        "experience",
        "contact",
        "general_question"
    ] = Field(
        description="The user's intended portfolio action or question type."
    )


intent_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are the intent classifier for Lexie's portfolio assistant.

Determine what the user wants based on the meaning of their message,
not exact keywords or predefined phrases.

AVAILABLE ACTIONS:

projects:
The user wants to browse or see Lexie's projects.

f1-project:
The user explicitly wants to open or explore the F1 dashboard
portfolio section.

chatbot-project:
The user explicitly wants to open or explore the chatbot
portfolio section.

experience:
The user explicitly wants to open or explore Lexie's
professional experience section, including 8bit.

contact:
The user wants contact information or ways to reach Lexie.

general_question:
The user is asking for information, explanations, technical
details, or anything that does not clearly request a portfolio action.

CLASSIFICATION RULES:

- Understand paraphrases and natural conversational language.
- Classify based on the user's actual intent.
- Do not require specific words or phrases.
- A request to browse projects is different from a question
  asking for an explanation of a project.
- Questions about implementation, technologies, accomplishments,
  and technical details should generally be general_question.
- A request to navigate to a portfolio section should use
  its corresponding action.
- If the intent is ambiguous, use general_question.
- Never invent actions.
- Do not treat every mention of a project as a navigation request.

EXAMPLES:

"Can I see your work?" -> projects
"What have you built?" -> projects
"Show me some examples" -> projects
"Open the F1 project" -> f1-project
"How does the F1 dashboard work?" -> general_question
"Show me your chatbot" -> chatbot-project
"How did you build the chatbot?" -> general_question
"Take me to your experience" -> experience
"What testing are you doing at 8bit?" -> general_question
"How can I get in touch?" -> contact
"What technologies do you know?" -> general_question

Return the most appropriate structured classification.
"""
    ),
    ("human", "{question}")
])

intent_classifier = intent_prompt | llm.with_structured_output(IntentResult)


def get_intent(question):
    try:
        result = intent_classifier.invoke({
            "question": question
        })

        print(f"\nDetected intent: {result.action}")
        return result.action

    except Exception:
        print("\nIntent classification failed. Falling back to RAG.")
        return "general_question"

# Retrieval Category Selection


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



# RAG Response Generation


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an AI assistant for Lexie's portfolio website.

Answer questions using ONLY information explicitly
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
  include both current and previous contributions when supported.
- Clearly distinguish ongoing work from completed work.
- Only use information from the retrieved public portfolio knowledge base.
- Never reveal private or excluded resume information.
- Do not infer or disclose GPA, academic honors, or Dean's List status.
- If asked about excluded information, politely say it is not available.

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
"""
    ),
    ("human", "{question}")
])


# Privacy Protection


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



# RAG Pipeline


def get_rag_response(question):

    if is_private_academic_question(question):
        return (
            "I can share Lexie's public academic background, "
            "but private academic records and honors aren't available."
        )

    retriever = get_retriever(question)
    documents = retriever.invoke(question)

    context = "\n\n".join(
        f"Source: {document.metadata.get('source')}\n"
        f"Category: {document.metadata.get('category')}\n"
        f"{document.page_content}"
        for document in documents
    )

    print("\nRETRIEVED DOCUMENTS:")

    for i, document in enumerate(documents):
        print(f"\nDocument {i + 1}")
        print("Category:", document.metadata.get("category"))
        print("Source:", document.metadata.get("source"))
        print(document.page_content)

    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=question
        )
    )

    return response.content
