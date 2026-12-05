# NLP Portfolio Assistant

## Overview
An AI-powered chatbot designed to answer questions about Lexie's background, technical skills, projects, and software engineering experience.

The project originally used intent classification with a PyTorch neural network and has since been upgraded to a Retrieval-Augmented Generation (RAG) architecture.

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

### Original Backend and Frontend
- Uses Flask to expose a REST API.
- Accepts user messages through a POST endpoint.
- Validates incoming requests.
- Returns predefined intent-based responses.
- Uses HTML, CSS, and JavaScript for the interactive chat interface.

## Current RAG Architecture

The chatbot now uses Retrieval-Augmented Generation to retrieve relevant information from a personal knowledge base before generating answers.

### Document Processing
- Uses Markdown files as its knowledge sources.
- Uses LangChain document loaders.
- Splits documents into smaller text chunks.
- Uses configurable chunk sizes and overlapping text to preserve context.

### Embeddings
- Uses Google's Gemini embedding API through LangChain.
- Embedding model: gemini-embedding-001.
- Converts text chunks into numerical vectors.

### Vector Database
- Uses FAISS to store and search document embeddings.
- Retrieves the five most relevant chunks for a question.
- Preserves document metadata, including source information.

### Language Model
- Uses Groq for LLM inference.
- Uses the openai/gpt-oss-120b model.
- Generates conversational answers using retrieved document context.

### Prompt Engineering
- Instructs the model to answer using retrieved context.
- Prevents unsupported claims about Lexie's background and experience.
- Distinguishes completed work from work currently in progress.
- Encourages concise, conversational responses.

### Flask Integration
- Uses Flask to expose the RAG pipeline through a REST API.
- Maintains the POST /predict endpoint.
- Validates incoming JSON requests.
- Passes user questions to the RAG pipeline.
- Returns generated answers and optional navigation actions.

### Frontend Integration
- Uses JavaScript to send messages to the Flask backend.
- Displays generated responses with a typing effect.
- Supports project-card displays and contact links.
- Supports navigation to relevant portfolio sections.

## Current Project Status
- Original intent-classification chatbot implemented.
- Markdown ingestion implemented.
- Gemini embeddings integrated.
- FAISS vector store created and tested with Gemini embeddings
- Retrieval tested with multiple questions.
- Groq generation integrated and tested.
- Flask REST API integrated with the RAG pipeline.
- Frontend connected to the RAG backend.
- Navigation actions integrated.
- Private academic information protected by a response guard.
- Knowledge base continues to be refined.
