import torch
import numpy as np

# Load the existing trained model
training_data = torch.load(
    "chatbot/data.pth",
    map_location="cpu",
    weights_only=True
)

# Extract the trained weights and biases
weights = {
    "layer1_weight": training_data["model_state"]["layer1.weight"].numpy().tolist(),
    "layer1_bias": training_data["model_state"]["layer1.bias"].numpy().tolist(),
    "layer2_weight": training_data["model_state"]["layer2.weight"].numpy().tolist(),
    "layer2_bias": training_data["model_state"]["layer2.bias"].numpy().tolist(),
    "all_words": training_data["all_words"],
    "tags": training_data["tags"],
    "input_size": training_data["input_size"],
    "hidden_size": training_data["hidden_size"],
    "output_size": training_data["output_size"]
}

# Save in a lightweight JSON format
with open("chatbot/model_weights.json", "w", encoding="utf-8") as file:
    import json
    json.dump(weights, file)

print("Model successfully converted to NumPy-compatible JSON.")
