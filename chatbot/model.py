# Proccess the numerical input and predict which intent the message belongs to
import torch
import torch.nn as nn

class NeuralNet(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(NeuralNet, self).__init__()

        # First layer: receives the bag-of-words input
        self.layer1 = nn.Linear(input_size, hidden_size)

        # Activation function
        self.relu = nn.ReLU()

        # Second layer: produces a score for each intent
        self.layer2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # Pass the input through the first layer
        output = self.layer1(x)

        # Apply the activation function
        output = self.relu(output)

        # Pass the result through the second layer
        output = self.layer2(output)

        return output
