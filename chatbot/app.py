from flask import Flask, request, jsonify
from flask_cors import CORS
from chatbot.chat import get_chatbot_response

# Initialize the Flask application
app = Flask(__name__)

# Allow requests from the frontend
CORS(app)


@app.route("/predict", methods=["POST"])
def predict():
    """Receive a user message and return a chatbot response."""

    # Get the incoming JSON data
    data = request.get_json(silent=True)

    # Validate the request
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Invalid request. Expected JSON data."}), 400

    message = data.get("message")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please provide a valid message."}), 400

    try:
        # Generate the chatbot response
        response = get_chatbot_response(message.strip())

        return jsonify(response), 200

    except Exception:
        app.logger.exception("Error generating chatbot response")
        return jsonify({"error": "Something went wrong. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True)
