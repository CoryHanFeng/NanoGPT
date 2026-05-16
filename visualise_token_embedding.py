import os
import matplotlib.pyplot as plt
import tiktoken
import torch
from model import GPT, GPTConfig
from sklearn.decomposition import PCA
import json
from collections import Counter
import numpy as np

# Command line confgs
# --------------------------------------------------------------------------------------
init_from = 'gpt2' # Base model as the default, so it can also allow for finetuned weights
out_dir = 'out-quotes' # directory that contains the checkpoint
device = 'cuda' if torch.cuda.is_available() else 'cpu'
exec(open('configurator.py').read())
# --------------------------------------------------------------------------------------

print(f"device: {device}")

# Load either the fine-tuned or default model
if init_from == "resume":
    # Load the fine-tuned model
    checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
    model = GPT(GPTConfig(**checkpoint['model_args']))
    state_dict = checkpoint['model']
    # Remove the _orig_mod that torch compiles adds to state dictionaries
    for k in list(state_dict.keys()):
        if k.startswith("_orig_mod."):
            # Rename key to match the uncompiled model's parameter names
            state_dict[k[len("_orig_mod."):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
else:
    # load the pretrained gpt weights
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
model.eval().to(device)

# Use the tokenizer
encode = lambda t: tiktoken.get_encoding("gpt2").encode(t)

# Load the evaluation data
with open("eval_data.json", "r", encoding="utf-8") as f:
    eval_data = json.load(f)

# Combine all prompts and responses into one text
all_text_ = " ".join([pair["prompt"] + " " + pair["response"] for pair in eval_data])

# split texts into individual words
# strip punctuation, so that only words appear
all_wrds = [wrd.strip('.,;:!?"\'""\u201c\u201d').lower() for wrd in all_text_.split()]

# remove the short words
no_short_wrd = [wrd for wrd in all_wrds if len(wrd) > 4]

# remove common eEnglish words as we only want to visualise motivational words
stop_words = {
'this', 'that', 'these', 'those', 'with', 'from', 'have', 'been',
    'were', 'will', 'would', 'should', 'could', 'their', 'them', 'they',
    'your', 'what', 'when', 'where', 'which', 'while', 'about', 'into',
    'than', 'then', 'some', 'just', 'like', 'also', 'only', 'such',
    'very', 'more', 'most', 'much', 'many', 'over', 'after', 'before',
    'because', 'through', 'between', 'against', 'during', 'without'
}
# remove the stop words
fltrd_wrds = [wrd for wrd in no_short_wrd if wrd not in stop_words]

# count word frequency and take the most common 25, using collections library
wrd_freqs = Counter(fltrd_wrds)
top_25_wrds = [wrd for wrd, freq in wrd_freqs.most_common(25)]

# add leading spaces for tokenization
processed_wrds = [" " + wrd for wrd in top_25_wrds]

# tokenize each word
token_ids = [encode(word)[0] for word in processed_wrds]

# get the embedding vector, extracting the transformers word token embeddings,
# move the wte to cpu and create numpy arrays
token_embeddings = model.transformer.wte.weight.detach().cpu().numpy()[token_ids]

# the dimension of a token is a 768 dimension embedding so we much reduce it down to 2d to visualise it
pca = PCA(n_components=2)
reduced = pca.fit_transform(token_embeddings)

# Used to print out the absolute mean difference between the models

# # load fine-tuned model for comparison
# checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device)
# finetuned_model = GPT(GPTConfig(**checkpoint['model_args']))
# state_dict = checkpoint['model']
# for k in list(state_dict.keys()):
#     if k.startswith('_orig_mod.'):
#         state_dict[k[len('_orig_mod.'):]] = state_dict.pop(k)
# finetuned_model.load_state_dict(state_dict)
# finetuned_model.eval().to(device)
#
# # compare mean embedding difference
# ft_emb = finetuned_model.transformer.wte.weight.detach().cpu().numpy()
# base_emb = model.transformer.wte.weight.detach().cpu().numpy()
# diff = np.abs(base_emb - ft_emb).mean()
# print(f"Mean embedding difference: {diff}")
#
# # plot fine-tuned embeddings for comparison
# ft_token_embeddings = ft_emb[token_ids]
# ft_reduced = pca.fit_transform(ft_token_embeddings)


# plot the embeddings
plt.figure(figsize=(18,12))
# create a scatterplot with all rows and columns from reduced with a dot size of 50
plt.scatter(reduced[:,0], reduced[:,1], s = 50)
for i, word in enumerate(top_25_wrds):
    # remove the leading space for visualisation, with the anchor point at the centre of the word and the label to the north
    plt.annotate(word.strip(), (reduced[i,0], reduced[i,1]), xytext=(5,5), textcoords='offset points', fontsize= 15)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.2f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.2f}%)")
plt.tight_layout()
plt.show()

