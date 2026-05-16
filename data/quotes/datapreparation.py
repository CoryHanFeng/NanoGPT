from datasets import load_dataset
import os
import numpy as np
import tiktoken
import json

# load the dataset from hugging face
dataset = load_dataset("asuender/motivational-quotes", "quotes")

# Extract the quote field only
data = [item["quote"] for item in dataset["train"]]
# print(data[:1])

# take out the first 30 instances so that they can be used for prompt pairs
eval_data = data[:30]
# Use the rest for training
train_data = data[30:]

# Generate eval_data.json by splitting each quote
pairs = []
for quote in eval_data:
    words = quote.split()
    # find the midpoint of words
    mid = len(words) // 2
    # create the prompt and response
    # Prompt is the first half of the word
    prompt = " ".join(words[:mid])
    # Response is the second half of the word
    response = " " + " ".join(words[mid:])
    pairs.append({"prompt": prompt, "response": response})

# Print out the first 3 pairs
# for i in range(0,3):
#     print(pairs[i])

with open("eval_data.json", "w", encoding = 'utf-8') as f:
    # use ensure_ascii = False so that curly quotes are not escaped
    json.dump(pairs, f, indent =2, ensure_ascii = False)

# Join all the training data into a single string
train_text = "\n".join(train_data)

# split into a train and validation set to measure loss when fine-tuning the model
n = len(train_text)
train_split = train_text[:int(n*0.8)]
val_split = train_text[int(n*0.8):]

# Tokenize the training and validation data
# Follow the original
enc = tiktoken.get_encoding("gpt2")
train_ids = np.array(enc.encode_ordinary(train_split), dtype=np.uint16)
val_ids = np.array(enc.encode_ordinary(val_split), dtype=np.uint16)

# Save the tokenized data to files
train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

