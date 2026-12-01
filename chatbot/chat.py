import random
import json
import torch

from chatbot.model import NeuralNet
from chatbot.nltk_utils import tokenize, bag_of_words


# Load the trained model
FILE = "chatbot/data.pth"
training_data = torch.load(FILE, weights_only=True)

input_size = training_data["input_size"]
hidden_size = training_data["hidden_size"]
output_size = training_data["output_size"]

# Get the words and intents the model learned during training
all_words = training_data["all_words"]
tags = training_data["tags"]

# Rebuild the model and load its saved weights
model = NeuralNet(input_size, hidden_size, output_size)
model.load_state_dict(training_data["model_state"])
model.eval()


# Load the chatbot's responses
with open("chatbot/intents.json", "r", encoding="utf-8") as file:
    intents = json.load(file)


# Connect each intent to the section it should scroll to
navigation = {
    "projects": "projects",
    "f1_dashboard": "f1-project",
    "f1_technical": "f1-project",
    "chatbot": "chatbot-project",
    "skills": "skills",
    "eightbit": "experience",
    "technical_contributions": "experience",
    "experience": "experience",
    "contact": "contact"
}


def predict_class(sentence):

    # Turn the message into words the model can understand
    sentence_tokens = tokenize(sentence)
    X = bag_of_words(sentence_tokens, all_words)

    # Convert the words into a tensor for the model
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(0)

    # Get the model's prediction
    with torch.no_grad():
        output = model(X)

    # Find the intent with the highest probability
    probabilities = torch.softmax(output, dim=1)
    probability, predicted_class = torch.max(probabilities, dim=1)

    tag = tags[predicted_class.item()]

    return tag, probability.item()


def get_response(tag):

    # Find a response that matches the predicted intent
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "I'm not sure how to answer that yet."


def get_chatbot_response(message):

    # Figure out what the user is asking about
    tag, probability = predict_class(message)

    # Only use the prediction if the model is confident enough
    if probability > 0.75:
        response = get_response(tag)

        result = {
            "answer": response,
            "action": navigation.get(tag)
        }

        # Include contact links when the user asks about contact information
        if tag == "contact":
            result["links"] = [
                {
                    "label": "Email",
                    "url": "mailto:lexieiniba@gmail.com"
                },
                {
                    "label": "GitHub",
                    "url": "https://github.com/lexieiniba"
                },
                {
                    "label": "LinkedIn",
                    "url": "YOUR_LINKEDIN_URL"
                }
            ]

        return result

    # Ask the user to rephrase if the model isn't confident
    return {
        "answer": "I'm sorry, I didn't quite understand that. Could you rephrase?",
        "action": None
    }