"""Download Meta's fastText (Common Crawl + Wikipedia) vectors for Hindi and Marathi
from Hugging Face and save only the top-N most frequent words.

Designed for Google Colab: the full models are ~7 GB (hi) and ~4.5 GB (mr), but the
saved output is only ~120 MB per language at N=100k.

Colab setup (run first, in its own cell):
    !pip install -q fasttext-wheel huggingface_hub

Outputs (per language), in OUT_DIR:
    {lang}_top{N}.npy        float32 array, shape (N, 300), row i = word i
    {lang}_top{N}_vocab.txt  one word per line, in frequency order
"""

import gc
import os

import fasttext
import numpy as np
from huggingface_hub import hf_hub_download

LANGS = ["hi", "mr"]
TOP_N = 100_000
OUT_DIR = "embeddings"  # in Colab, e.g. "/content/drive/MyDrive/MLSSProject/embeddings"

os.makedirs(OUT_DIR, exist_ok=True)

for lang in LANGS:
    print(f"[{lang}] downloading model.bin ...")
    path = hf_hub_download(repo_id=f"facebook/fasttext-{lang}-vectors", filename="model.bin")
    model = fasttext.load_model(path)

    # get_words() returns the vocabulary sorted by corpus frequency (most frequent first)
    words = model.get_words()[:TOP_N]
    vecs = np.stack([model.get_word_vector(w) for w in words]).astype(np.float32)

    np.save(os.path.join(OUT_DIR, f"{lang}_top{TOP_N}.npy"), vecs)
    with open(os.path.join(OUT_DIR, f"{lang}_top{TOP_N}_vocab.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(words))
    print(f"[{lang}] saved {vecs.shape}; first words: {words[:10]}")

    # Free RAM and disk before the next language (the hi model alone needs ~7 GB of each)
    del model
    gc.collect()
    os.remove(os.path.realpath(path))
