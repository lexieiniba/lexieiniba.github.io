from flask import Flask, request, jsonify
from flask_cors import CORS

from rag import get_rag_response, get_intent, is_private_academic_question

app = Flask(__name__)

CORS(app, resources={
    r"/predict": {
        "origins": [
            "https://lexieiniba.github.io",
            "https://www.lexieiniba.github.io"
        ]
    }
})


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if not data or not isinstance(data, dict):
        return jsonify({
            "error": "Invalid request. Expected JSON data."
        }), 400

    message = data.get("message")

    if not isinstance(message, str) or not message.strip():
        return jsonify({
            "error": "Please provide a valid message."
        }), 400

    try:
        message = message.strip()

        # Protect private academic information before classification.
        if is_private_academic_question(message):
            return jsonify({
                "answer": (
                    "I can share Lexie's public academic background, "
                    "but private academic records and honors aren't available."
                ),
                "action": "general_question"
            }), 200

        # Determine the user's intent using Groq.
        action = get_intent(message)

        # Handle portfolio actions separately from RAG.
        if action == "projects":
            response = "Here are some of Lexie's projects."

        elif action == "contact":
            response = "You can reach Lexie through the contact links below."

        elif action in [
            "f1-project",
            "chatbot-project",
            "experience"
        ]:
            response = "Taking you to the relevant portfolio section."

        else:
            # General questions use the existing RAG pipeline.
            response = get_rag_response(message)

        return jsonify({
            "answer": response,
            "action": action
        }), 200

    except Exception:
        app.logger.exception("Error generating chatbot response")

        return jsonify({
            "error": "Something went wrong. Please try again."
        }), 500


if __name__ == "__main__":
    app.run()
