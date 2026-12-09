"""Sanity-check the embeddings saved by modal_get_embeddings.py, on Modal.

Run:  modal run verify_embeddings.py
Then paste the printed output back to Claude.
"""

import modal

TOP_N = 100_000

app = modal.App("mlss-verify-embeddings")
image = modal.Image.debian_slim(python_version="3.11").pip_install("numpy<2")
vol = modal.Volume.from_name("mlss-embeddings")

# Probe words: nearest neighbours of these should look sensible
PROBES = {
    "hi": ["राजा", "डॉक्टर", "महिला", "दिल्ली", "पानी"],
    "mr": ["राजा", "डॉक्टर", "स्त्री", "पुणे", "पाणी"],
}


@app.function(image=image, volumes={"/data": vol})
def verify():
    import os

    import numpy as np

    print("Files in volume:")
    for f in sorted(os.listdir("/data")):
        print(f"  {f}  {os.path.getsize('/data/' + f) / 1e6:.1f} MB")

    for lang in ["hi", "mr"]:
        X = np.load(f"/data/{lang}_top{TOP_N}.npy")
        words = open(f"/data/{lang}_top{TOP_N}_vocab.txt", encoding="utf-8").read().split("\n")
        norms = np.linalg.norm(X, axis=1)
        print(f"\n===== {lang} =====")
        print(f"shape {X.shape}, dtype {X.dtype}, vocab lines {len(words)}, unique {len(set(words))}")
        print(f"NaN/inf: {int((~np.isfinite(X)).sum())}, zero rows: {int((norms == 0).sum())}")
        print(f"norm min/median/max: {norms.min():.3f} / {np.median(norms):.3f} / {norms.max():.3f}")
        print("first 20 words:", words[:20])
        print("words 50000-50010:", words[50000:50010])
        print("last 10 words:", words[-10:])
        dev = sum(any("ऀ" <= c <= "ॿ" for c in w) for w in words)
        print(f"share containing Devanagari: {dev / len(words):.1%}")

        Xn = X / np.maximum(norms[:, None], 1e-8)
        idx = {w: i for i, w in enumerate(words)}
        for p in PROBES[lang]:
            if p not in idx:
                print(f"  {p}: NOT IN VOCAB")
                continue
            sims = Xn @ Xn[idx[p]]
            nn = [words[j] for j in np.argsort(-sims)[1:9]]
            print(f"  {p} -> {nn}")


@app.local_entrypoint()
def main():
    verify.remote()
