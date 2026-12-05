from flask import Flask, request, jsonify
from flask_cors import CORS
from rag import get_rag_response

app = Flask(__name__)
CORS(app, resources={
    r"/predict": {
        "origins": [
            "https://lexieiniba.github.io",
            "https://www.lexieiniba.github.io"
        ]
    }
})


def get_navigation_action(message):
    """Determine whether the user wants to navigate the portfolio."""

    message = message.lower()

    navigation_rules = {
        "projects": [
            "show me your projects",
            "what projects have you built",
            "show your work",
            "your projects"
        ],
        "f1-project": [
            "f1 dashboard",
            "formula 1 dashboard",
            "tell me about your f1",
            "f1 project",
            "formula 1 project",
            "your formula 1 project"
        ],
        "chatbot-project": [
            "your chatbot",
            "tell me about your chatbot",
            "nlp chatbot",
            "portfolio assistant"
        ],
        "experience": [
            "8bit",
            "eightbit",
            "open source experience"
        ],
        "contact": [
            "how can i contact you",
            "your contact information",
            "contact you",
            "your email"
        ]
    }

    for action, phrases in navigation_rules.items():
        if any(phrase in message for phrase in phrases):
            return action

    return None


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not data or not isinstance(data, dict):
        return jsonify({"error": "Invalid request. Expected JSON data."}), 400

    message = data.get("message")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please provide a valid message."}), 400

    try:
        message = message.strip()

        action = get_navigation_action(message)

        if action == "contact":
            response = "You can reach Lexie through the contact links below."
        else:
            response = get_rag_response(message)

        return jsonify({
            "answer": response,
            "action": action
        }), 200

    except Exception:
        app.logger.exception("Error generating chatbot response")
        return jsonify({"error": "Something went wrong. Please try again."}), 500


if __name__ == "__main__":
    app.run()
