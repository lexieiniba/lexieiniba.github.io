import random
import json
import numpy as np

from chatbot.nltk_utils import tokenize, bag_of_words


# Load the converted model weights
with open("chatbot/model_weights.json", "r", encoding="utf-8") as file:
    training_data = json.load(file)

layer1_weight = np.array(training_data["layer1_weight"])
layer1_bias = np.array(training_data["layer1_bias"])
layer2_weight = np.array(training_data["layer2_weight"])
layer2_bias = np.array(training_data["layer2_bias"])

all_words = training_data["all_words"]
tags = training_data["tags"]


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
    # Convert the message into a bag-of-words vector
    sentence_tokens = tokenize(sentence)
    X = np.array(bag_of_words(sentence_tokens, all_words), dtype=np.float32)

    # First linear layer followed by ReLU
    hidden = np.dot(X, layer1_weight.T) + layer1_bias
    hidden = np.maximum(hidden, 0)

    # Second linear layer
    output = np.dot(hidden, layer2_weight.T) + layer2_bias

    # Softmax probabilities
    exp_output = np.exp(output - np.max(output))
    probabilities = exp_output / np.sum(exp_output)

    # Find the most likely intent
    predicted_class = np.argmax(probabilities)

    tag = tags[predicted_class]
    probability = probabilities[predicted_class]

    return tag, float(probability)


def get_response(tag):
    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "I'm not sure how to answer that yet."


def get_chatbot_response(message):
    tag, probability = predict_class(message)

    if probability > 0.75:
        response = get_response(tag)

        result = {
            "answer": response,
            "action": navigation.get(tag)
        }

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

    return {
        "answer": "I'm sorry, I didn't quite understand that. Could you rephrase?",
        "action": None
    }
