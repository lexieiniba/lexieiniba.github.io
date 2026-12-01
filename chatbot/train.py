import json
from pathlib import Path

import numpy as np
import torch

from chatbot.nltk_utils import tokenize, stem, bag_of_words
from chatbot.model import NeuralNet


# Get the file paths relative to this script so they work
# even if the program is run from a different directory
BASE_DIR = Path(__file__).resolve().parent
INTENTS_FILE = BASE_DIR / "intents.json"
MODEL_FILE = BASE_DIR / "data.pth"


# Load the intents that contain our example messages and responses
with open(INTENTS_FILE, "r", encoding="utf-8") as file:
    intents = json.load(file)


# These lists will hold the vocabulary, intent names, and training examples
all_words = []
tags = []
xy = []

# Go through each intent and collect its example messages
for intent in intents["intents"]:
    tag = intent["tag"]
    tags.append(tag)

    for pattern in intent["patterns"]:
        # Split each example sentence into individual words
        word_list = tokenize(pattern)

        # Add the words to our vocabulary and keep track of which
        # intent each example belongs to
        all_words.extend(word_list)
        xy.append((word_list, tag))


# Remove punctuation that doesn't help us identify the user's intent
ignore_words = ["?", "!", ".", ","]

# Reduce words to their root form so similar words are treated alike
# For example, "working" and "worked" can share the same stem
all_words = [
    stem(word)
    for word in all_words
    if word not in ignore_words
]

# Remove duplicate words and sort everything to keep the vocabulary consistent
all_words = sorted(set(all_words))
tags = sorted(set(tags))


# Turn each example sentence into a bag of words.
# This gives the neural network a numerical representation of the sentence.
X_train = []
y_train = []

for pattern_sentence, tag in xy:
    # Create a bag of words using the vocabulary we collected above
    bag = bag_of_words(pattern_sentence, all_words)

    # Convert the intent name into its corresponding numerical label
    label = tags.index(tag)

    X_train.append(bag)
    y_train.append(label)


# NumPy arrays make it easier to organize the training data
X_train = np.array(X_train)
y_train = np.array(y_train)


# PyTorch uses tensors as the input and output data for the model
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)


# Set up the neural network based on the size of our training data
input_size = len(all_words)
hidden_size = 8
output_size = len(tags)

learning_rate = 0.001
num_epochs = 1000

model = NeuralNet(input_size, hidden_size, output_size)


# Cross entropy measures how far the model's predictions are from
# the correct intent labels. Adam adjusts the model weights during training.
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)


# Train the model using our example messages
for epoch in range(num_epochs):

    # Run the training examples through the neural network
    outputs = model(X_train)

    # Compare the predictions with the correct labels to calculate the loss
    loss = criterion(outputs, y_train)

    # Clear the gradients from the previous training step
    optimizer.zero_grad()

    # Calculate how each model weight contributed to the error
    loss.backward()

    # Update the weights to help the model make better predictions
    optimizer.step()

    # Print the loss every 100 epochs to see how training is progressing
    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Save the trained model along with the vocabulary and intent labels.
# The chatbot needs these later to process new messages in the same format.
model_data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags
}

torch.save(model_data, MODEL_FILE)

# Print a quick summary so we can confirm the model was trained and saved
print(f"Training complete. Model saved to {MODEL_FILE}")
print(f"Training examples: {len(X_train)}")
print(f"Vocabulary size: {input_size}")
print(f"Number of intents: {output_size}")
