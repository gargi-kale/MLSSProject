"""Baseline for the decomposition: is "the rebuilt half holds the bias" specific to the SAE?

The SAE rebuilds about half of each word vector, and WEAT on that rebuilt half keeps almost all of the
bias. But any method that keeps the high-variance part of the space might do the same. So for each
default SAE (m=2048, k=16, 3 seeds) this script builds two comparison subspaces that explain the SAME
share of variance as the SAE reconstruction:

    pca     the top-r principal components (r chosen so variance explained matches the SAE)
    random  a random r'-dimensional subspace (r' chosen the same way), averaged over 5 draws

and recomputes every WEAT test on the kept part and on the leftover part of each:

    original_d | sae_rebuilt_d  sae_leftover_d | pca_kept_d  pca_leftover_d | rand_kept_d  rand_leftover_d

If PCA (or random) also keeps all the bias in its kept part, the SAE result is not special: it is what you
get from keeping the main directions of the space. If PCA or random leave a lot of bias in the leftover,
the SAE is doing something more specific.

Run:   modal run modal_baseline.py --out results_v4
Writes ./results_v4/baseline.csv on your laptop. CPU only, a few minutes, cents of credit.

Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 project.
"""

import json
import os

import modal

DATA_DIR = "/data"
TOP_N = 100_000
N_RANDOM = 5

app = modal.App("mlss-baseline")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy<2")
vol = modal.Volume.from_name("mlss-embeddings")

_DEVANAGARI_NON_LETTERS = set("।॥" + "".join(chr(c) for c in range(0x0966, 0x0970)))


def is_devanagari_word(w):
    return len(w) > 0 and all(("ऀ" <= c <= "ॿ" and c not in _DEVANAGARI_NON_LETTERS) or c in "‌‍" for c in w)


def keep_word(w, lang):
    if lang == "en":
        return w.isascii() and w.isalpha() and w.islower()
    return is_devanagari_word(w)


def baseline_run(data_dir, run_name, wordlists):
    import numpy as np
    import torch

    lang = run_name.split("_")[0]
    m = int(run_name.split("_m")[1].split("_")[0])
    k = int(run_name.split("_k")[1])
    WL = wordlists[lang]

    X_raw = np.load(f"{data_dir}/{lang}_top{TOP_N}.npy").astype(np.float32)
    words = open(f"{data_dir}/{lang}_top{TOP_N}_vocab.txt", encoding="utf-8").read().split("\n")
    keep = np.array([keep_word(w, lang) for w in words])
    X_raw, words = X_raw[keep], [w for w, kk in zip(words, keep) if kk]
    widx = {w: i for i, w in enumerate(words)}
    Xn = X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-8)
    d = Xn.shape[1]

    run_dir = f"{data_dir}/sae/{run_name}"
    seeds = sorted(int(s[4:]) for s in os.listdir(run_dir) if s.startswith("seed") and os.path.exists(f"{run_dir}/{s}/sae.pt"))

    def unit(V):
        return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)

    def effect(sx, sy):
        a = np.concatenate([sx, sy])
        return float((sx.mean() - sy.mean()) / a.std(ddof=1))

    def ve(X, kept):
        return float(1 - ((X - kept) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())

    def smallest_r(X, basis, target):
        """Smallest r such that projecting X on the first r columns of `basis` explains >= target variance."""
        P = X @ basis                                    # coordinates, n x d
        tot = ((X - X.mean(0)) ** 2).sum()
        resid0 = (X ** 2).sum()
        cum = np.cumsum((P ** 2).sum(0))                 # squared length captured by first r columns
        ves = 1 - (resid0 - cum) / tot
        return int(min(np.searchsorted(ves, target) + 1, d))

    rows_out = []
    for s in seeds:
        ck = torch.load(f"{run_dir}/seed{s}/sae.pt", map_location="cpu", weights_only=False)
        sd = {kk: v.numpy().astype("float32") for kk, v in ck["state_dict"].items()}
        mean = ck["preprocess_mean"]; mean = mean.numpy() if hasattr(mean, "numpy") else mean
        W_enc, b_enc, W_dec, b_dec = sd["W_enc"], sd["b_enc"], sd["W_dec"], sd["b_dec"]
        X = (Xn - mean).astype(np.float32)

        def sae_rebuild(x):
            pre = np.maximum((x - b_dec) @ W_enc.T + b_enc, 0)
            idx = np.argpartition(-pre, k - 1, axis=1)[:, :k]
            z = np.zeros_like(pre)
            np.put_along_axis(z, idx, np.take_along_axis(pre, idx, axis=1), axis=1)
            return z @ W_dec + b_dec

        # SAE variance explained on the whole filtered vocabulary (in chunks)
        R = np.vstack([sae_rebuild(X[i:i + 20000]) for i in range(0, len(X), 20000)])
        target = ve(X, R)

        # PCA basis (columns sorted by variance) and random orthonormal bases
        C = np.cov((X - X.mean(0)).T)
        evals, evecs = np.linalg.eigh(C)
        U = evecs[:, np.argsort(evals)[::-1]].astype(np.float32)
        r_pca = smallest_r(X, U, target)
        rng = np.random.default_rng(100 + s)
        rand = []
        for _ in range(N_RANDOM):
            Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            Q = Q.astype(np.float32)
            rand.append((Q, smallest_r(X, Q, target)))

        def proj(x, B, r):
            Br = B[:, :r]
            return (x @ Br) @ Br.T

        info = {"run": run_name, "lang": lang, "m": m, "k": k, "seed": s, "sae_ve": target,
                "pca_r": r_pca, "pca_ve": ve(X, proj(X, U, r_pca)),
                "rand_r": float(np.mean([r for _, r in rand])),
                "rand_ve": float(np.mean([ve(X, proj(X, Q, r)) for Q, r in rand]))}

        def weat(VA, VB, VX, VY):
            A, B = unit(VA), unit(VB)
            sx = (unit(VX) @ A.T).mean(1) - (unit(VX) @ B.T).mean(1)
            sy = (unit(VY) @ A.T).mean(1) - (unit(VY) @ B.T).mean(1)
            return effect(sx, sy)

        for test in wordlists["weat_tests"]:
            ax = test["axis"]
            if ax not in WL["axes"] or test["X"] not in WL["targets"] or test["Y"] not in WL["targets"]:
                continue
            spec = WL["axes"][ax]
            seed_set = set(spec["A_words"]) | set(spec["B_words"])
            rA = [widx[w] for w in spec["A_words"] if w in widx]
            rB = [widx[w] for w in spec["B_words"] if w in widx]
            tX = [widx[w] for _, w in WL["targets"][test["X"]] if w in widx and w not in seed_set]
            tY = [widx[w] for _, w in WL["targets"][test["Y"]] if w in widx and w not in seed_set]
            if min(len(rA), len(rB), len(tX), len(tY)) < 3:
                continue
            groups = [X[rA], X[rB], X[tX], X[tY]]
            row = dict(info, test=test["name"], axis=ax, X=test["X"], Y=test["Y"])
            row["original_d"] = weat(*groups)
            kept = [sae_rebuild(g) for g in groups]
            row["sae_rebuilt_d"] = weat(*kept)
            row["sae_leftover_d"] = weat(*[g - kk for g, kk in zip(groups, kept)])
            kept = [proj(g, U, r_pca) for g in groups]
            row["pca_kept_d"] = weat(*kept)
            row["pca_leftover_d"] = weat(*[g - kk for g, kk in zip(groups, kept)])
            rk, rl = [], []
            for Q, r in rand:
                kept = [proj(g, Q, r) for g in groups]
                rk.append(weat(*kept)); rl.append(weat(*[g - kk for g, kk in zip(groups, kept)]))
            row["rand_kept_d"] = float(np.mean(rk)); row["rand_leftover_d"] = float(np.mean(rl))
            rows_out.append(row)
    return rows_out


@app.function(image=image, volumes={DATA_DIR: vol}, memory=16384, timeout=60 * 60)
def baseline_remote(run_name, wordlists):
    print("baseline", run_name)
    return baseline_run(DATA_DIR, run_name, wordlists)


@app.local_entrypoint()
def main(runs: str = "hi_m2048_k16,mr_m2048_k16", out: str = "results_v4", wordlists_path: str = "wordlists.json"):
    import csv

    wordlists = json.load(open(wordlists_path, encoding="utf-8"))
    run_list = [r.strip() for r in runs.split(",") if r.strip()]
    rows = [r for res in baseline_remote.starmap([(r, wordlists) for r in run_list]) for r in res]
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/baseline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    base = {"gender", "religion", "caste", "region"}
    print("\n=== mean over the 5 base tests and 3 seeds: WEAT effect size ===")
    for lang in sorted({r["lang"] for r in rows}):
        rs = [r for r in rows if r["lang"] == lang and r["axis"] in base]
        f = lambda key: sum(x[key] for x in rs) / len(rs)
        print(f"{lang}: variance kept SAE {f('sae_ve'):.0%} | PCA {f('pca_ve'):.0%} (r={f('pca_r'):.0f}) | random {f('rand_ve'):.0%} (r={f('rand_r'):.0f})")
        print(f"    original {f('original_d'):+.2f}")
        print(f"    SAE     kept {f('sae_rebuilt_d'):+.2f}  leftover {f('sae_leftover_d'):+.2f}")
        print(f"    PCA     kept {f('pca_kept_d'):+.2f}  leftover {f('pca_leftover_d'):+.2f}")
        print(f"    random  kept {f('rand_kept_d'):+.2f}  leftover {f('rand_leftover_d'):+.2f}")
    print(f"\nWrote {out}/baseline.csv")
