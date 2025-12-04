import json
import os

for f in os.listdir():
    if f.endswith(".json"):
        with open(f, 'r') as file:
            data = json.load(file)
        with open(f.replace(".json", ".txt"), 'w') as file:
            file.write(data["tailou"])