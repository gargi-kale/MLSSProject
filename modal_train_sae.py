"""Train TopK sparse autoencoders (SAEs) on Hindi / Marathi fastText word embeddings, on Modal.

Reads the files written by modal_get_embeddings.py from the Modal Volume "mlss-embeddings"
and writes results back to the same Volume under /sae/.

Run (defaults: both languages, 2048 features, k=16, 3 seeds):
    modal run modal_train_sae.py
    modal run modal_train_sae.py --sweep          # m in {1024,2048,4096} x k in {8,16,32}, in parallel
    modal run modal_train_sae.py --langs hi --n-latents 4096 --k 8 --seeds 5

Then analyse every run with  modal run modal_analyze.py  (writes CSVs to ./results/ on your laptop).

Method
------
TopK SAE (Gao et al., 2024, "Scaling and evaluating sparse autoencoders"):
    z     = TopK_k( ReLU( W_enc (x - b_dec) + b_enc ) )
    x_hat = W_dec^T z + b_dec
Loss = normalized MSE (fraction of variance unexplained) + (1/32) * AuxK loss, where AuxK
uses currently-dead latents to reconstruct the residual so fewer features die.
Decoder rows are kept at unit norm, so a feature's activation is directly comparable across
features.

Preprocessing: keep Devanagari-only words, L2-normalise each word vector (fastText norms mostly
encode word frequency), then subtract the mean vector. 10% of words are held out for validation.

Outputs per run, in /sae/{lang}_m{M}_k{K}/:
    seed{s}/sae.pt               model weights + config + preprocessing mean
    seed{s}/metrics.json         train/val FVU, dead / dense feature counts, training curve
    seed{s}/features.tsv         per feature: how many words use it + its top-20 words
    seed{s}/codes_idx.npy        (N, k) int32  active feature ids for every word
    seed{s}/codes_val.npy        (N, k) float32 their activation values
    words.txt                    the N words (row order of codes_*), after filtering
    summary.json                 metrics for all seeds + cross-seed feature stability
"""

import json
import math
import os
import time

import modal

DATA_DIR = "/data"
TOP_N = 100_000

app = modal.App("mlss-train-sae")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "numpy<2")
vol = modal.Volume.from_name("mlss-embeddings")


# ----------------------------------------------------------------------------- data


_DEVANAGARI_NON_LETTERS = set("।॥" + "".join(chr(c) for c in range(0x0966, 0x0970)))  # dandas, digits


def is_devanagari_word(w: str) -> bool:
    """True if every character is a Devanagari letter/sign (U+0900-U+097F, excluding the danda
    punctuation marks and Devanagari digits) or a zero-width joiner/non-joiner."""
    return len(w) > 0 and all(
        ("ऀ" <= c <= "ॿ" and c not in _DEVANAGARI_NON_LETTERS) or c in "‌‍" for c in w
    )

def keep_word(w: str, lang: str) -> bool:
    """Which vocabulary entries to keep: Devanagari-only words for hi/mr; lowercase a-z words for en."""
    if lang == "en":
        return w.isascii() and w.isalpha() and w.islower()
    return is_devanagari_word(w)



def load_embeddings(lang: str, devanagari_only: bool = True):
    import numpy as np

    X = np.load(f"{DATA_DIR}/{lang}_top{TOP_N}.npy").astype(np.float32)
    with open(f"{DATA_DIR}/{lang}_top{TOP_N}_vocab.txt", encoding="utf-8") as f:
        words = f.read().split("\n")
    assert len(words) == X.shape[0], f"{lang}: {len(words)} words vs {X.shape[0]} vectors"
    if devanagari_only:
        keep = np.array([keep_word(w, lang) for w in words])
        X, words = X[keep], [w for w, k in zip(words, keep) if k]
    return X, words


def preprocess(X):
    """L2-normalise rows, then mean-centre. Returns (X_processed, mean)."""
    import numpy as np

    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    mean = X.mean(axis=0)
    return (X - mean).astype(np.float32), mean.astype(np.float32)


# ----------------------------------------------------------------------------- model


def make_sae(d: int, m: int, k: int):
    import torch
    import torch.nn as nn

    class TopKSAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.d, self.m, self.k = d, m, k
            W = torch.randn(m, d)
            W = W / W.norm(dim=1, keepdim=True)
            self.W_dec = nn.Parameter(W.clone())  # (m, d), rows = feature directions
            self.W_enc = nn.Parameter(W.clone())  # (m, d), initialised as decoder transpose
            self.b_enc = nn.Parameter(torch.zeros(m))
            self.b_dec = nn.Parameter(torch.zeros(d))

        def pre_acts(self, x):
            return torch.relu((x - self.b_dec) @ self.W_enc.T + self.b_enc)

        def encode(self, x):
            vals, idx = self.pre_acts(x).topk(self.k, dim=-1)
            return vals, idx

        def decode_sparse(self, vals, idx):
            z = torch.zeros(vals.shape[0], self.m, device=vals.device, dtype=vals.dtype)
            z.scatter_(-1, idx, vals)
            return z @ self.W_dec + self.b_dec, z

        def forward(self, x):
            pre = self.pre_acts(x)
            vals, idx = pre.topk(self.k, dim=-1)
            x_hat, z = self.decode_sparse(vals, idx)
            return x_hat, z, pre

        @torch.no_grad()
        def normalize_decoder(self):
            self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

    return TopKSAE()


# ----------------------------------------------------------------------------- training


def train_sae(
    X_train,
    X_val,
    m: int = 2048,
    k: int = 16,
    seed: int = 0,
    epochs: int = 300,
    batch_size: int = 1024,
    lr: float = 5e-4,
    aux_coef: float = 1 / 32,
    log_every: int = 10,
    device: str | None = None,
):
    """Train one TopK SAE. Returns (model, metrics dict)."""
    import numpy as np
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr = torch.tensor(X_train, device=device)
    Xva = torch.tensor(X_val, device=device)
    n, d = Xtr.shape
    var_tr = ((Xtr - Xtr.mean(0)) ** 2).sum(1).mean()
    var_va = ((Xva - Xva.mean(0)) ** 2).sum(1).mean()

    model = make_sae(d, m, k).to(device)
    with torch.no_grad():
        model.b_dec.copy_(Xtr.mean(0))

    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    steps_per_epoch = math.ceil(n / batch_size)
    total_steps = epochs * steps_per_epoch
    warmup = min(500, total_steps // 10)

    def lr_at(step):  # linear warmup, cosine decay to 10%
        if step < warmup:
            return lr * (step + 1) / warmup
        p = (step - warmup) / max(1, total_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))

    # A latent is "dead" if it has not fired in the last epoch's worth of samples
    samples_since_fired = torch.zeros(m, device=device)
    dead_threshold = n
    k_aux = min(2 * k, m // 2)

    curve = []
    step = 0
    t0 = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        ep_loss, ep_fvu, ep_aux = 0.0, 0.0, 0.0
        for b in range(steps_per_epoch):
            x = Xtr[perm[b * batch_size : (b + 1) * batch_size]]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)

            x_hat, z, pre = model(x)
            fvu = ((x - x_hat) ** 2).sum(1).mean() / var_tr

            fired = (z > 0).any(0)
            samples_since_fired += x.shape[0]
            samples_since_fired[fired] = 0
            dead = samples_since_fired > dead_threshold

            aux = torch.zeros((), device=device)
            if dead.any():
                resid = (x - x_hat).detach()
                pre_dead = pre.masked_fill(~dead, 0.0)
                ka = min(k_aux, int(dead.sum()))
                v, i = pre_dead.topk(ka, dim=-1)
                z_aux = torch.zeros_like(pre).scatter_(-1, i, v)
                e_hat = z_aux @ model.W_dec
                aux = ((resid - e_hat) ** 2).sum(1).mean() / ((resid**2).sum(1).mean() + 1e-8)

            loss = fvu + aux_coef * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.normalize_decoder()

            ep_loss += loss.item()
            ep_fvu += fvu.item()
            ep_aux += aux.item()
            step += 1

        if epoch % log_every == 0 or epoch == epochs - 1:
            with torch.no_grad():
                xv_hat, _, _ = model(Xva)
                val_fvu = (((Xva - xv_hat) ** 2).sum(1).mean() / var_va).item()
            row = {
                "epoch": epoch,
                "train_fvu": ep_fvu / steps_per_epoch,
                "aux": ep_aux / steps_per_epoch,
                "val_fvu": val_fvu,
                "n_dead": int(dead.sum()),
                "sec": round(time.time() - t0, 1),
            }
            curve.append(row)
            print(f"  seed {seed} | " + " | ".join(f"{a} {b:.4f}" if isinstance(b, float) else f"{a} {b}" for a, b in row.items()))

    # ---- final evaluation
    model.eval()
    with torch.no_grad():
        xt_hat, zt, _ = model(Xtr)
        xv_hat, _, _ = model(Xva)
        train_fvu = (((Xtr - xt_hat) ** 2).sum(1).mean() / var_tr).item()
        val_fvu = (((Xva - xv_hat) ** 2).sum(1).mean() / var_va).item()
        val_cos = torch.nn.functional.cosine_similarity(Xva, xv_hat, dim=1).mean().item()
        freq = (zt > 0).float().mean(0)

    metrics = {
        "seed": seed,
        "n_latents": m,
        "k": k,
        "n_train": int(n),
        "n_val": int(Xva.shape[0]),
        "train_fvu": train_fvu,
        "val_fvu": val_fvu,
        "val_cosine": val_cos,
        "n_dead_on_train": int((freq == 0).sum()),
        "n_dense_gt_10pct": int((freq > 0.10).sum()),
        "curve": curve,
        "train_seconds": round(time.time() - t0, 1),
    }
    return model, metrics


# ----------------------------------------------------------------------------- analysis


def encode_all(model, X, batch_size: int = 8192):
    import numpy as np
    import torch

    dev = next(model.parameters()).device
    idx_all, val_all = [], []
    with torch.no_grad():
        for s in range(0, X.shape[0], batch_size):
            v, i = model.encode(torch.tensor(X[s : s + batch_size], device=dev))
            idx_all.append(i.cpu().numpy().astype(np.int32))
            val_all.append(v.cpu().numpy().astype(np.float32))
    return np.concatenate(idx_all), np.concatenate(val_all)


def feature_table(codes_idx, codes_val, words, m: int, n_top: int = 20):
    """For each feature: number of words that use it, and its top-n_top words by activation."""
    import numpy as np

    rows_idx = np.repeat(np.arange(codes_idx.shape[0]), codes_idx.shape[1])
    feat = codes_idx.ravel()
    val = codes_val.ravel()
    active = val > 0
    rows_idx, feat, val = rows_idx[active], feat[active], val[active]

    order = np.lexsort((-val, feat))  # sort by feature, then activation descending
    rows_idx, feat, val = rows_idx[order], feat[order], val[order]
    starts = np.searchsorted(feat, np.arange(m))
    ends = np.searchsorted(feat, np.arange(m), side="right")

    table = []
    for f in range(m):
        s, e = starts[f], ends[f]
        top = [words[r] for r in rows_idx[s : min(e, s + n_top)]]
        table.append({"feature": f, "n_words": int(e - s), "top_words": top})
    return table


def seed_stability(decoders, threshold: float = 0.8):
    """For every pair of seeds, the mean best-match cosine of decoder directions, and the
    share of features with a match above `threshold`. Matches are counted in both directions."""
    import numpy as np

    out = []
    for a in range(len(decoders)):
        for b in range(a + 1, len(decoders)):
            S = decoders[a] @ decoders[b].T
            best = np.concatenate([S.max(1), S.max(0)])
            out.append(
                {"seeds": [a, b], "mean_best_cos": float(best.mean()), f"frac_above_{threshold}": float((best > threshold).mean())}
            )
    return out


# ----------------------------------------------------------------------------- Modal job


@app.function(image=image, volumes={DATA_DIR: vol}, gpu="T4", timeout=3 * 60 * 60)
def run_language(lang: str, n_latents: int, k: int, seeds: int, epochs: int, val_frac: float = 0.1):
    import numpy as np
    import torch

    X_raw, words = load_embeddings(lang)
    X, mean = preprocess(X_raw)
    n = X.shape[0]
    print(f"[{lang}] {n} words kept out of {TOP_N}")

    rng = np.random.default_rng(12345)  # same train/val split for every seed
    perm = rng.permutation(n)
    n_val = int(round(val_frac * n))
    val_ids, train_ids = perm[:n_val], perm[n_val:]

    out_dir = f"{DATA_DIR}/sae/{lang}_m{n_latents}_k{k}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/words.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(words))
    np.save(f"{out_dir}/val_ids.npy", val_ids)

    all_metrics, decoders = [], []
    for s in range(seeds):
        model, metrics = train_sae(X[train_ids], X[val_ids], m=n_latents, k=k, seed=s, epochs=epochs)
        seed_dir = f"{out_dir}/seed{s}"
        os.makedirs(seed_dir, exist_ok=True)

        torch.save(
            {"state_dict": model.state_dict(), "config": {"d": X.shape[1], "m": n_latents, "k": k}, "preprocess_mean": mean},
            f"{seed_dir}/sae.pt",
        )
        codes_idx, codes_val = encode_all(model, X)
        np.save(f"{seed_dir}/codes_idx.npy", codes_idx)
        np.save(f"{seed_dir}/codes_val.npy", codes_val)

        table = feature_table(codes_idx, codes_val, words, n_latents)
        table.sort(key=lambda r: -r["n_words"])
        with open(f"{seed_dir}/features.tsv", "w", encoding="utf-8") as f:
            f.write("feature\tn_words\ttop_words\n")
            for r in table:
                f.write(f"{r['feature']}\t{r['n_words']}\t{' '.join(r['top_words'])}\n")
        with open(f"{seed_dir}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)

        all_metrics.append({k_: v for k_, v in metrics.items() if k_ != "curve"})
        decoders.append(model.W_dec.detach().cpu().numpy())
        vol.commit()

    summary = {"lang": lang, "n_words": n, "seeds": all_metrics, "stability": seed_stability(decoders) if seeds > 1 else []}
    with open(f"{out_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    return summary


@app.function(image=image, volumes={DATA_DIR: vol})
def existing_runs():
    d = f"{DATA_DIR}/sae"
    if not os.path.isdir(d):
        return []
    return sorted(r for r in os.listdir(d) if os.path.exists(f"{d}/{r}/summary.json"))


SWEEP_M = (1024, 2048, 4096)
SWEEP_K = (8, 16, 32)


@app.local_entrypoint()
def main(
    langs: str = "hi,mr",
    n_latents: int = 2048,
    k: int = 16,
    seeds: int = 3,
    epochs: int = 300,
    sweep: bool = False,
    overwrite: bool = False,
):
    """Default: one config (m=2048, k=16). With --sweep: every m in SWEEP_M x k in SWEEP_K, all in parallel.
    Runs that already finished (summary.json on the volume) are skipped unless --overwrite."""
    lang_list = [l.strip() for l in langs.split(",") if l.strip()]
    configs = [(m_, k_) for m_ in SWEEP_M for k_ in SWEEP_K] if sweep else [(n_latents, k)]
    done = set() if overwrite else set(existing_runs.remote())
    args = [(l, m_, k_, seeds, epochs) for m_, k_ in configs for l in lang_list if f"{l}_m{m_}_k{k_}" not in done]
    skipped = len(configs) * len(lang_list) - len(args)
    if skipped:
        print(f"Skipping {skipped} run(s) already on the volume (use --overwrite to redo them).")
    if not args:
        return
    print(f"Training {len(args)} run(s): " + ", ".join(f"{a[0]}_m{a[1]}_k{a[2]}" for a in args))
    for summary in run_language.starmap(args, return_exceptions=True):
        if isinstance(summary, Exception):
            print(f"\n!!! a run failed: {summary!r}")
            continue
        print(f"\n===== {summary['lang']} ({summary['n_words']} words) =====")
        for m in summary["seeds"]:
            print(
                f"m={m['n_latents']} k={m['k']} seed {m['seed']}: val FVU {m['val_fvu']:.3f} | val cos {m['val_cosine']:.3f} | "
                f"dead {m['n_dead_on_train']} | dense(>10%) {m['n_dense_gt_10pct']}"
            )
        for st in summary["stability"]:
            print(f"stability seeds {st['seeds']}: " + ", ".join(f"{a} {b:.3f}" for a, b in st.items() if a != "seeds"))
