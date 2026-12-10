"""Download fastText Hindi/Marathi vectors on Modal and save the top-N words to a Modal Volume.

Nothing large touches your laptop: Modal downloads the ~7 GB / ~4.5 GB models from
Hugging Face, keeps only the TOP_N most frequent words, and writes small files to the
Volume "mlss-embeddings".

Run:
    pip install modal && modal setup        # once
    modal run modal_get_embeddings.py

Optional: copy the results to your laptop (~240 MB total):
    modal volume get mlss-embeddings / ./embeddings

Later Modal jobs (e.g. SAE training) can mount the same Volume at /data.
"""

import modal

TOP_N = 100_000

app = modal.App("mlss-get-embeddings")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "fasttext-wheel", "huggingface_hub", "numpy<2"
)
vol = modal.Volume.from_name("mlss-embeddings", create_if_missing=True)


@app.function(image=image, volumes={"/data": vol}, memory=32768, timeout=60 * 60)
def extract(lang: str, top_n: int = TOP_N):
    import os

    import fasttext
    import numpy as np
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=f"facebook/fasttext-{lang}-vectors", filename="model.bin", cache_dir="/tmp/hf"
    )
    model = fasttext.load_model(path)

    # get_words() is sorted by corpus frequency, most frequent first
    words = model.get_words()[:top_n]
    vecs = np.stack([model.get_word_vector(w) for w in words]).astype(np.float32)

    np.save(f"/data/{lang}_top{top_n}.npy", vecs)
    with open(f"/data/{lang}_top{top_n}_vocab.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(words))
    vol.commit()
    return lang, vecs.shape, words[:10]


@app.local_entrypoint()
def main(langs: str = "hi,mr"):
    # Languages run in parallel on separate containers.  English control:  modal run modal_get_embeddings.py --langs en
    for lang, shape, first in extract.map([l.strip() for l in langs.split(",") if l.strip()]):
        print(f"[{lang}] saved {shape}; first words: {first}")
