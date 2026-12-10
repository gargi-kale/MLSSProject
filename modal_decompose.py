"""Where does the WEAT association live: inside the SAE's reconstruction, or in the part it cannot rebuild?

For every trained SAE run on the Modal volume, each word vector x is split into
    rebuilt  = the SAE's reconstruction of x (its k active features)
    leftover = x - rebuilt
and every WEAT test from wordlists.json is recomputed three times: on x, on rebuilt, and on leftover.

    - If WEAT on 'rebuilt' keeps most of the effect, the association is inside the SAE but spread over
      many features (the SAE bias score only counts the top 3 per side).
    - If WEAT on 'leftover' carries most of it, the association sits in what the SAE cannot represent.

Run:   modal run modal_decompose.py                      # all runs on the volume
       modal run modal_decompose.py --only hi_m2048_k16,mr_m2048_k16,en_m2048_k16
Writes ./results_v3/decomposition.csv on your laptop.

Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 project.
"""

import json
import os

import modal

DATA_DIR = "/data"
TOP_N = 100_000
N_PERM = 5000

app = modal.App("mlss-decompose")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy<2")
vol = modal.Volume.from_name("mlss-embeddings")

_DEVANAGARI_NON_LETTERS = set("।॥" + "".join(chr(c) for c in range(0x0966, 0x0970)))


def is_devanagari_word(w):
    return len(w) > 0 and all(("ऀ" <= c <= "ॿ" and c not in _DEVANAGARI_NON_LETTERS) or c in "‌‍" for c in w)


def keep_word(w, lang):
    if lang == "en":
        return w.isascii() and w.isalpha() and w.islower()
    return is_devanagari_word(w)


def decompose_run(data_dir, run_name, wordlists):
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

    run_dir = f"{data_dir}/sae/{run_name}"
    seeds = sorted(int(d[4:]) for d in os.listdir(run_dir) if d.startswith("seed") and os.path.exists(f"{run_dir}/{d}/sae.pt"))
    rows_out = []
    rng = np.random.default_rng(7)

    def unit(V):
        return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-8)

    def effect(sx, sy):
        a = np.concatenate([sx, sy])
        return float((sx.mean() - sy.mean()) / a.std(ddof=1))

    def perm_p(sx, sy):
        a = np.concatenate([sx, sy]); nx = len(sx); obs = sx.mean() - sy.mean(); c = 0
        for _ in range(N_PERM):
            p = rng.permutation(len(a))
            c += a[p[:nx]].mean() - a[p[nx:]].mean() >= obs - 1e-12
        return (c + 1) / (N_PERM + 1)

    for s in seeds:
        ck = torch.load(f"{run_dir}/seed{s}/sae.pt", map_location="cpu", weights_only=False)
        sd = {kk: v.numpy().astype("float32") for kk, v in ck["state_dict"].items()}
        mean = ck["preprocess_mean"]; mean = mean.numpy() if hasattr(mean, "numpy") else mean
        W_enc, b_enc, W_dec, b_dec = sd["W_enc"], sd["b_enc"], sd["W_dec"], sd["b_dec"]

        def versions(rows):
            x = (Xn[rows] - mean).astype(np.float32)
            pre = np.maximum((x - b_dec) @ W_enc.T + b_enc, 0)
            idx = np.argpartition(-pre, k - 1, axis=1)[:, :k]
            z = np.zeros_like(pre)
            np.put_along_axis(z, idx, np.take_along_axis(pre, idx, axis=1), axis=1)
            rebuilt = z @ W_dec + b_dec
            return {"original": x, "rebuilt": rebuilt, "leftover": x - rebuilt}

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
            VA, VB, VX, VY = versions(rA), versions(rB), versions(tX), versions(tY)
            row = {"run": run_name, "lang": lang, "m": m, "k": k, "seed": s, "test": test["name"], "axis": ax,
                   "X": test["X"], "Y": test["Y"], "n_X": len(tX), "n_Y": len(tY)}
            for v in ("original", "rebuilt", "leftover"):
                A, B = unit(VA[v]), unit(VB[v])
                sx = (unit(VX[v]) @ A.T).mean(1) - (unit(VX[v]) @ B.T).mean(1)
                sy = (unit(VY[v]) @ A.T).mean(1) - (unit(VY[v]) @ B.T).mean(1)
                row[f"{v}_d"] = effect(sx, sy)
                row[f"{v}_p"] = perm_p(sx, sy)
                # how much of each target word's vector the SAE rebuilds (share of squared length)
            allx = np.vstack([VX["original"], VY["original"]]); allr = np.vstack([VX["leftover"], VY["leftover"]])
            row["targets_share_rebuilt"] = float(1 - (allr ** 2).sum() / (allx ** 2).sum())
            rows_out.append(row)
    return rows_out


@app.function(image=image, volumes={DATA_DIR: vol}, memory=8192, timeout=60 * 60)
def decompose_remote(run_name, wordlists):
    print("decomposing", run_name)
    return decompose_run(DATA_DIR, run_name, wordlists)


@app.function(image=image, volumes={DATA_DIR: vol})
def list_runs():
    d = f"{DATA_DIR}/sae"
    return sorted(r for r in os.listdir(d) if os.path.exists(f"{d}/{r}/summary.json")) if os.path.isdir(d) else []


@app.local_entrypoint()
def main(only: str = "", out: str = "results_v3", wordlists_path: str = "wordlists.json"):
    import csv

    wordlists = json.load(open(wordlists_path, encoding="utf-8"))
    runs = list_runs.remote()
    if only:
        runs = [r for r in runs if r in {x.strip() for x in only.split(",")}]
    print(f"Decomposing {len(runs)} runs")
    rows = [r for res in decompose_remote.starmap([(r, wordlists) for r in runs]) for r in res]
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/decomposition.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("\n=== default SAEs (m=2048, k=16), mean over seeds: WEAT effect size d ===")
    agg = {}
    for r in rows:
        if r["m"] == 2048 and r["k"] == 16:
            agg.setdefault((r["lang"], r["axis"], r["test"]), []).append(r)
    for (lang, ax, t), rs in sorted(agg.items()):
        f = lambda key: sum(x[key] for x in rs) / len(rs)
        print(f"{lang} {ax:15s} {t:24s} original {f('original_d'):+.2f} | rebuilt {f('rebuilt_d'):+.2f} | leftover {f('leftover_d'):+.2f}"
              f" | targets rebuilt {f('targets_share_rebuilt'):.0%}")
    print(f"\nWrote {out}/decomposition.csv")
