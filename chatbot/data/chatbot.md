
# NLP Portfolio Chatbot

## Overview
An AI-powered chatbot designed to answer questions
about Lexie's background, technical skills, projects,
and software engineering experience.

The project began as an intent-classification chatbot
and is being upgraded to a Retrieval-Augmented
Generation (RAG) architecture.

## Original NLP Architecture

### Text Processing
- Uses NLTK for tokenization and stemming.
- Converts text into bag-of-words features.
- Classifies questions into 12 intent categories.

### Machine Learning Model
- Uses PyTorch.
- Implements a feedforward neural network.
- Trained on 156 labeled patterns.
- Uses a vocabulary of 214 words.
- Trained for 1,000 epochs.
- Achieved a training loss of 0.0504.

### Backend
- Uses Flask to expose a REST API.
- Accepts user messages through a POST endpoint.
- Validates incoming requests.
- Returns chatbot responses.

### Frontend
- Uses HTML, CSS, and JavaScript.
- Sends user messages to the Flask backend.
- Displays chatbot responses in an interactive interface.

## Current RAG Architecture (In Development)

The chatbot is being upgraded to use Retrieval-Augmented
Generation instead of relying exclusively on predefined
intent responses.

### Document Processing
- Uses PDF and Markdown documents as knowledge sources.
- Uses LangChain document loaders.
- Splits documents into smaller text chunks.

### Embeddings
- Uses Hugging Face sentence-transformers.
- Embedding model: all-MiniLM-L6-v2.
- Converts text chunks into numerical vectors.

### Vector Database
- Uses FAISS to store and search document embeddings.
- Retrieves the three most relevant chunks for a question.

### Language Model
- Uses Groq for LLM inference.
- Uses the openai/gpt-oss-120b model.
- Generates answers using retrieved document context.

### Prompt Engineering
- Instructs the model to answer using provided context.
- Instructs the model not to invent personal information.
- Returns an uncertainty response when information
  is not available in the knowledge base.

## Current Project Status
- PDF ingestion implemented.
- Hugging Face embeddings implemented.
- FAISS vector store created and tested.
- Retrieval tested with multiple questions.
- Groq generation integrated and tested.
- Flask integration and expanded knowledge base
  are still in development.
