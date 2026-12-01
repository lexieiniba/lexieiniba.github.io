import json
from collections import Counter

with open("chatbot/intents.json", "r", encoding="utf-8") as file:
    data = json.load(file)

intents = data["intents"]

tags = [intent["tag"] for intent in intents]
patterns = [
    pattern
    for intent in intents
    for pattern in intent["patterns"]
]

words = set()

for pattern in patterns:
    words.update(pattern.lower().split())

print("Dataset Statistics")
print(f"Number of intents: {len(tags)}")
print(f"Number of training examples: {len(patterns)}")
print(f"Unique words (basic count): {len(words)}")

print("\nExamples per intent:")

for intent in intents:
    print(f"{intent['tag']}: {len(intent['patterns'])}")
