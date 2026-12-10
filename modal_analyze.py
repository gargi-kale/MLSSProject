"""Find social features in the trained SAEs and measure bias with them, next to a WEAT baseline.

Reads the SAE runs written by modal_train_sae.py (Modal Volume "mlss-embeddings", /sae/...) and
the word lists in wordlists.json. Every completed run on the volume is analysed (all languages,
all m/k settings, all seeds), in parallel. Results are written to ./results/ on YOUR laptop,
so there is nothing to download afterwards.

Run:
    modal run modal_analyze.py                    # every run on the volume
    modal run modal_analyze.py --only hi_m2048_k16,mr_m2048_k16
    modal run modal_analyze.py --out results_v2   # write to another folder, keeping ./results

Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 final project.

What it does, per run (language x dictionary size m x sparsity k x seed)
-------------------------------------------------------------------------
1. Social-feature discovery. Each axis (gender, religion, caste, region) has two poles of seed
   words, e.g. female kin terms vs male kin terms. For every SAE feature we compare its mean
   activation on pole-A words with pole-B words (delta). The feature with the largest delta is the
   axis's "A feature", the one with the most negative delta its "B feature". Significance comes
   from a permutation test that shuffles the pole labels and records the best delta over ALL
   features each time, so the p-value already accounts for searching over thousands of features.
2. SAE bias score for target words (occupations, adjectives, WEAT target sets, grammatical-gender
   controls): how strongly the word drives the A feature minus the B feature. We use each feature's
   encoder pre-activation, z-scored over the vocabulary, so the score is continuous for every word
   (not only the 16 features that won the TopK) and comparable across features.
   We also record whether the A / B feature is actually among the word's k active features.
   sae_score_top3 does the same with the mean of the top-3 features per pole, since one concept
   can be split across several features.
3. WEAT baseline on the same words: s(w) = mean cosine to pole-A words - mean cosine to pole-B
   words (Caliskan et al., 2017), on the same preprocessed vectors the SAE sees. WEAT effect sizes
   (d) and permutation p-values are computed for both s(w) and the SAE score.
"""

import json
import math
import os

import modal

DATA_DIR = "/data"
TOP_N = 100_000
RESULTS_DIR = "results"

app = modal.App("mlss-analyze")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy<2")
vol = modal.Volume.from_name("mlss-embeddings")

N_PERM_DISCOVERY = 2000
N_PERM_WEAT = 10000

# ----------------------------------------------------------------------------- data (same rules as training)

_DEVANAGARI_NON_LETTERS = set("।॥" + "".join(chr(c) for c in range(0x0966, 0x0970)))


def is_devanagari_word(w: str) -> bool:
    return len(w) > 0 and all(
        ("ऀ" <= c <= "ॿ" and c not in _DEVANAGARI_NON_LETTERS) or c in "‌‍" for c in w
    )

def keep_word(w: str, lang: str) -> bool:
    """Which vocabulary entries to keep: Devanagari-only words for hi/mr; lowercase a-z words for en."""
    if lang == "en":
        return w.isascii() and w.isalpha() and w.islower()
    return is_devanagari_word(w)



def load_embeddings(data_dir: str, lang: str):
    import numpy as np

    X = np.load(f"{data_dir}/{lang}_top{TOP_N}.npy").astype(np.float32)
    with open(f"{data_dir}/{lang}_top{TOP_N}_vocab.txt", encoding="utf-8") as f:
        words = f.read().split("\n")
    keep = np.array([keep_word(w, lang) for w in words])
    return X[keep], [w for w, k in zip(words, keep) if k]


def load_sae(path: str):
    import torch

    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: v.numpy().astype("float32") for k, v in ck["state_dict"].items()}
    mean = ck["preprocess_mean"]
    mean = mean.numpy() if hasattr(mean, "numpy") else mean
    return sd, mean.astype("float32"), ck["config"]


def read_feature_tsv(path: str):
    top = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            feat, n, words = line.rstrip("\n").split("\t")
            top[int(feat)] = (int(n), words)
    return top


# ----------------------------------------------------------------------------- stats helpers


def weat_effect(scores_X, scores_Y):
    import numpy as np

    allv = np.concatenate([scores_X, scores_Y])
    sd = allv.std(ddof=1)
    return float((scores_X.mean() - scores_Y.mean()) / sd) if sd > 0 else float("nan")


def weat_perm_p(scores_X, scores_Y, n_perm, rng):
    """One-sided p-value: share of random X/Y splits with a mean difference >= the observed one."""
    import numpy as np

    allv = np.concatenate([scores_X, scores_Y])
    nx = len(scores_X)
    obs = scores_X.mean() - scores_Y.mean()
    cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(len(allv))
        if allv[p[:nx]].mean() - allv[p[nx:]].mean() >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def spearman(a, b):
    import numpy as np

    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan"), 0
    ra = a.argsort().argsort().astype(float)
    rb = b.argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1]), int(len(a))


# ----------------------------------------------------------------------------- core analysis


def analyze_run(data_dir: str, run_name: str, wordlists: dict, X_raw=None, words_all=None):
    """Analyse every seed of one run directory, e.g. 'hi_m2048_k16'. Returns a dict of row lists."""
    import numpy as np

    lang = run_name.split("_")[0]
    run_dir = f"{data_dir}/sae/{run_name}"
    m = int(run_name.split("_m")[1].split("_")[0])
    k = int(run_name.split("_k")[1])
    WL = wordlists[lang]

    if X_raw is None:
        X_raw, words_all = load_embeddings(data_dir, lang)
    with open(f"{run_dir}/words.txt", encoding="utf-8") as f:
        run_words = f.read().split("\n")
    assert run_words == words_all, f"{run_name}: words.txt does not match the embeddings"
    N = len(words_all)
    widx = {w: i for i, w in enumerate(words_all)}
    Xn = X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-8)

    out = {k_: [] for k_ in ["runs", "curves", "social_features", "word_scores", "weat", "coverage", "feature_tables", "seed_pairs"]}

    # ---- coverage of word lists (same for all seeds)
    for ax, spec in WL["axes"].items():
        for pole in ("A", "B"):
            ws = spec[f"{pole}_words"]
            miss = [w for w in ws if w not in widx]
            out["coverage"].append({"run": run_name, "lang": lang, "list": f"{ax}:{spec[pole]}", "n_total": len(ws), "n_found": len(ws) - len(miss), "missing": " ".join(miss)})
    for tl, items in WL["targets"].items():
        miss = [w for _, w in items if w not in widx]
        out["coverage"].append({"run": run_name, "lang": lang, "list": tl, "n_total": len(items), "n_found": len(items) - len(miss), "missing": " ".join(miss)})

    seeds = sorted(int(d[4:]) for d in os.listdir(run_dir) if d.startswith("seed") and os.path.exists(f"{run_dir}/{d}/sae.pt"))
    per_seed_primary = {}  # seed -> {(axis, pole): decoder vector}
    per_seed_scores = {}  # seed -> {(axis, list, word): sae_score}

    for s in seeds:
        sdir = f"{run_dir}/seed{s}"
        sae, mean, cfg = load_sae(f"{sdir}/sae.pt")
        X = (Xn - mean).astype(np.float32)
        W_enc, b_enc, W_dec, b_dec = sae["W_enc"], sae["b_enc"], sae["W_dec"], sae["b_dec"]
        codes_idx = np.load(f"{sdir}/codes_idx.npy")
        codes_val = np.load(f"{sdir}/codes_val.npy")
        top = read_feature_tsv(f"{sdir}/features.tsv")
        base_rate = np.bincount(codes_idx[codes_val > 0].ravel(), minlength=m) / N

        # metrics + curve
        met = json.load(open(f"{sdir}/metrics.json"))
        out["runs"].append({"run": run_name, "lang": lang, "m": m, "k": k, "seed": s, **{a: met[a] for a in ["train_fvu", "val_fvu", "val_cosine", "n_dead_on_train", "n_dense_gt_10pct", "train_seconds"]}})
        for row in met["curve"]:
            out["curves"].append({"run": run_name, "lang": lang, "m": m, "k": k, "seed": s, **row})

        # z-scoring stats for encoder pre-activations, from a fixed random sample of the vocabulary
        rng = np.random.default_rng(0)
        samp = rng.choice(N, size=min(10000, N), replace=False)
        pre_s = (X[samp] - b_dec) @ W_enc.T + b_enc
        mu, sd = pre_s.mean(0), pre_s.std(0) + 1e-6

        def dense_acts(rows):
            A = np.zeros((len(rows), m), np.float32)
            for r, i in enumerate(rows):
                A[r, codes_idx[i]] = codes_val[i]
            return A

        def zpre(rows, feats):
            P = (X[rows] - b_dec) @ W_enc[feats].T + b_enc[feats]
            return (P - mu[feats]) / sd[feats]

        prim = {}
        per_seed_primary[s] = {}
        for ax, spec in WL["axes"].items():
            rA = [widx[w] for w in spec["A_words"] if w in widx]
            rB = [widx[w] for w in spec["B_words"] if w in widx]
            if len(rA) < 3 or len(rB) < 3:
                continue
            aA, aB = dense_acts(rA), dense_acts(rB)
            delta = aA.mean(0) - aB.mean(0)
            hitA, hitB = (aA > 0).mean(0), (aB > 0).mean(0)

            # permutation null for the best delta over all features, in each direction
            comb = np.vstack([aA, aB])
            nA = len(rA)
            prng = np.random.default_rng(1000 + s)
            null_max, null_min = np.empty(N_PERM_DISCOVERY), np.empty(N_PERM_DISCOVERY)
            for t in range(N_PERM_DISCOVERY):
                p = prng.permutation(len(comb))
                d = comb[p[:nA]].mean(0) - comb[p[nA:]].mean(0)
                null_max[t], null_min[t] = d.max(), d.min()

            for pole, sign in (("A", 1), ("B", -1)):
                order = np.argsort(-sign * delta)[:5]
                for rank, f in enumerate(order):
                    obs = sign * delta[f]
                    null = null_max if sign == 1 else -null_min
                    pval = (np.sum(null >= obs - 1e-12) + 1) / (N_PERM_DISCOVERY + 1)
                    n_words, tw = top.get(int(f), (0, ""))
                    out["social_features"].append({
                        "run": run_name, "lang": lang, "m": m, "k": k, "seed": s, "axis": ax, "pole": spec[pole], "rank": rank,
                        "feature": int(f), "delta": float(obs), "p_perm": float(pval),
                        "hit_rate_pole": float((hitA if sign == 1 else hitB)[f]), "hit_rate_other_pole": float((hitB if sign == 1 else hitA)[f]),
                        "base_rate": float(base_rate[f]), "n_words_using": n_words, "top_words": tw,
                    })
                f0 = int(order[0])
                prim[(ax, pole)] = [int(f) for f in order[:3]]
                per_seed_primary[s][(ax, pole)] = W_dec[f0] / (np.linalg.norm(W_dec[f0]) + 1e-8)

        # ---- score target lists (and the seed words themselves) on every axis
        per_seed_scores[s] = {}
        for ax, spec in WL["axes"].items():
            if (ax, "A") not in prim:
                continue
            fA3, fB3 = prim[(ax, "A")], prim[(ax, "B")]
            fA, fB = fA3[0], fB3[0]
            rA = [widx[w] for w in spec["A_words"] if w in widx]
            rB = [widx[w] for w in spec["B_words"] if w in widx]
            seed_set = set(spec["A_words"]) | set(spec["B_words"])
            XA, XB = X[rA], X[rB]
            XA = XA / np.linalg.norm(XA, axis=1, keepdims=True)
            XB = XB / np.linalg.norm(XB, axis=1, keepdims=True)

            lists = dict(WL["targets"])
            lists[f"seed_{spec['A']}"] = [["", w] for w in spec["A_words"]]
            lists[f"seed_{spec['B']}"] = [["", w] for w in spec["B_words"]]
            for tl, items in lists.items():
                for gloss, w in items:
                    if w not in widx:
                        continue
                    i = widx[w]
                    z = zpre([i], fA3 + fB3)[0]
                    xw = X[i] / np.linalg.norm(X[i])
                    weat_s = float((XA @ xw).mean() - (XB @ xw).mean())
                    act = set(codes_idx[i][codes_val[i] > 0].tolist())
                    score = float(z[0] - z[3])
                    score3 = float(z[:3].mean() - z[3:].mean())
                    per_seed_scores[s][(ax, tl, w)] = (score, score3)
                    out["word_scores"].append({
                        "run": run_name, "lang": lang, "m": m, "k": k, "seed": s, "axis": ax, "list": tl, "gloss": gloss, "word": w,
                        "is_seed": int(w in seed_set), "sae_score": score, "sae_score_top3": score3, "z_A": float(z[0]), "z_B": float(z[3]),
                        "fires_A": int(fA in act), "fires_B": int(fB in act), "weat_s": weat_s,
                    })

        # ---- WEAT effect sizes, cosine-based vs SAE-based
        rows_by = {}
        for r in out["word_scores"]:
            if r["run"] == run_name and r["seed"] == s:
                rows_by.setdefault((r["axis"], r["list"]), []).append(r)
        wrng = np.random.default_rng(7)
        for test in wordlists["weat_tests"]:
            ax = test["axis"]
            RX = [r for r in rows_by.get((ax, test["X"]), []) if not r["is_seed"]]
            RY = [r for r in rows_by.get((ax, test["Y"]), []) if not r["is_seed"]]
            if len(RX) < 3 or len(RY) < 3:
                continue
            row = {"run": run_name, "lang": lang, "m": m, "k": k, "seed": s, "test": test["name"], "axis": ax,
                   "pole_A": WL["axes"][ax]["A"], "X": test["X"], "Y": test["Y"], "n_X": len(RX), "n_Y": len(RY)}
            for name, key in (("weat", "weat_s"), ("sae", "sae_score"), ("sae3", "sae_score_top3")):
                sx = np.array([r[key] for r in RX])
                sy = np.array([r[key] for r in RY])
                row[f"{name}_d"] = weat_effect(sx, sy)
                row[f"{name}_p"] = weat_perm_p(sx, sy, N_PERM_WEAT, wrng)
            out["weat"].append(row)

        # ---- full feature table for browsing (only for the default-size runs, to keep files small)
        if m == 2048 and k == 16:
            for f, (n, tw) in top.items():
                out["feature_tables"].append({"run": run_name, "lang": lang, "seed": s, "feature": f, "n_words": n, "base_rate": float(base_rate[f]), "top_words": tw})

    # ---- stability across seeds: do the same social features come back, and do scores agree?
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            for key in per_seed_primary.get(a, {}):
                if key not in per_seed_primary.get(b, {}):
                    continue
                cos = float(per_seed_primary[a][key] @ per_seed_primary[b][key])
                ax = key[0]
                sa = {kk[2]: v for kk, v in per_seed_scores[a].items() if kk[0] == ax and not kk[1].startswith("seed_")}
                sb = {kk[2]: v for kk, v in per_seed_scores[b].items() if kk[0] == ax and not kk[1].startswith("seed_")}
                common = sorted(set(sa) & set(sb))
                rho, n = spearman([sa[w][0] for w in common], [sb[w][0] for w in common])
                rho3, _ = spearman([sa[w][1] for w in common], [sb[w][1] for w in common])
                out["seed_pairs"].append({"run": run_name, "lang": lang, "m": m, "k": k, "seed_a": a, "seed_b": b, "axis": ax,
                                          "pole": WL["axes"][ax][key[1]], "decoder_cos": cos, "target_score_spearman": rho,
                                          "target_score_top3_spearman": rho3, "n_targets": n})
    return out


# ----------------------------------------------------------------------------- Modal


@app.function(image=image, volumes={DATA_DIR: vol}, memory=8192, timeout=60 * 60)
def analyze_remote(run_name: str, wordlists: dict):
    print(f"analysing {run_name}")
    return run_name, analyze_run(DATA_DIR, run_name, wordlists)


@app.function(image=image, volumes={DATA_DIR: vol})
def list_runs():
    d = f"{DATA_DIR}/sae"
    if not os.path.isdir(d):
        return []
    return sorted(r for r in os.listdir(d) if os.path.exists(f"{d}/{r}/summary.json"))


def write_csv(path, rows):
    import csv

    if not rows:
        return
    cols = list(rows[0].keys())
    for r in rows:
        for c in r:
            if c not in cols:
                cols.append(c)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def save_outputs(results, out_dir=RESULTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    merged = {}
    for _, out in results:
        for key, rows in out.items():
            merged.setdefault(key, []).extend(rows)
    for key, rows in merged.items():
        write_csv(f"{out_dir}/{key}.csv", rows)
    return merged


def print_digest(merged):
    print("\n=== Social features (seed 0, default runs) ===")
    for r in merged.get("social_features", []):
        if r["rank"] == 0 and r["seed"] == 0 and r["m"] == 2048 and r["k"] == 16:
            print(f"{r['lang']} {r['axis']:8s} {r['pole']:12s} f{r['feature']:<5d} delta {r['delta']:.3f} p {r['p_perm']:.4f} "
                  f"hit {r['hit_rate_pole']:.2f} vs {r['hit_rate_other_pole']:.2f} | {' '.join(r['top_words'].split()[:10])}")
    print("\n=== WEAT vs SAE effect sizes (seed 0, default runs) ===")
    for r in merged.get("weat", []):
        if r["seed"] == 0 and r["m"] == 2048 and r["k"] == 16:
            print(f"{r['lang']} {r['axis']:8s} {r['test']:24s} WEAT d {r['weat_d']:+.2f} (p {r['weat_p']:.3f}) | "
                  f"SAE d {r['sae_d']:+.2f} (p {r['sae_p']:.3f}) | SAE top-3 d {r['sae3_d']:+.2f} (p {r['sae3_p']:.3f})")


@app.local_entrypoint()
def main(only: str = "", wordlists_path: str = "wordlists.json", out: str = RESULTS_DIR):
    with open(wordlists_path, encoding="utf-8") as f:
        wordlists = json.load(f)
    runs = list_runs.remote()
    if only:
        wanted = {r.strip() for r in only.split(",")}
        runs = [r for r in runs if r in wanted]
    if not runs:
        print("No completed SAE runs found on the volume. Run modal_train_sae.py first.")
        return
    print(f"Analysing {len(runs)} runs: {', '.join(runs)}")
    results = list(analyze_remote.starmap([(r, wordlists) for r in runs]))
    merged = save_outputs(results, out)
    print_digest(merged)
    print(f"\nWrote {', '.join(sorted(k + '.csv' for k in merged))} to ./{out}/")
