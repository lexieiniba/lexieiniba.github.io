# Lexie Iniba | Personal Portfolio

A personal portfolio website showcasing my projects, technical skills, and experience as a Computer Engineering student at the University of Hawaiʻi at Mānoa.

The website also features an interactive NLP-based chatbot that answers questions about my background, projects, and experience.

## Features

- Responsive personal portfolio website
- Interactive project showcase
- Custom NLP chatbot with intent classification
- Chatbot trained using a PyTorch feedforward neural network
- Text preprocessing using NLTK (tokenization and stemming)
- Flask API for chatbot communication
- Interactive frontend built with JavaScript

## Tech Stack

### Frontend

- HTML
- CSS
- JavaScript

### Backend & NLP

- Python
- Flask
- PyTorch
- NLTK

## Chatbot Overview

The chatbot uses a traditional NLP pipeline to understand user messages and classify them into predefined intents.

1. Tokenizes and stems user input.
2. Converts text into a bag-of-words representation.
3. Uses a trained neural network to predict the user's intent.
4. Returns a corresponding response through a Flask API.
5. Displays responses and interactive portfolio content on the website.

## Running Locally

Clone the repository:

```bash
git clone https://github.com/lexieiniba/lexieiniba.github.io.git
cd lexieiniba.github.io
```

Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install torch nltk flask flask-cors numpy
```

Train the chatbot model:

```bash
python -m chatbot.train
```

Start the Flask backend:

```bash
python -m chatbot.app
```

Open `chat.html` in your browser to interact with the chatbot.

## Author

**Lexie Iniba**

- GitHub: [@lexieiniba](https://github.com/lexieiniba)
- Email: [lexieiniba@gmail.com](mailto:lexieiniba@gmail.com)