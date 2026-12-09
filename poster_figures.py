"""Extra compact figures for the 16:9 poster. Run: python poster_figures.py --results results_v2 --out figures_poster
Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 project."""
import argparse, collections, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_figures import HI, MR, INK, INK2, GRID, NEUTRAL, LANG_COLOR, LANG_NAME, feature_census, save

def fig_fit(R, F, out, m0=2048, k0=16):
    g = R.groupby(["lang", "m", "k"]).val_fvu.mean().reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.15]})
    styles = {1024: ":", 2048: "-", 4096: "--"}
    for lang in ("hi", "mr"):
        for m, ls in styles.items():
            d = g[(g.lang == lang) & (g.m == m)].sort_values("k")
            axs[0].plot(d.k, 100 * (1 - d.val_fvu), ls, marker="o", ms=7, lw=2.5, color=LANG_COLOR[lang])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=HI, lw=2.5, marker="o", label="Hindi"), Line2D([], [], color=MR, lw=2.5, marker="o", label="Marathi")]
    h += [Line2D([], [], color=INK2, lw=2.5, ls=ls, label=f"m = {m}") for m, ls in styles.items()]
    axs[0].legend(handles=h, loc="upper left", fontsize=12)
    axs[0].set_xscale("log", base=2); axs[0].set_xticks([8, 16, 32], ["8", "16", "32"])
    axs[0].set_xlabel("active features per word (k)"); axs[0].set_ylabel("% variance explained, held-out words")
    axs[0].set_title("SAEs generalise to unseen words", loc="left")
    c = feature_census(F)
    cats = [("topical / mixed", "meaning\n(topics, names, places)"), ("stem", "one word stem,\nmany inflections"), ("suffix", "grammatical\nending")]
    y = np.arange(3)
    for off, lang in ((-0.19, "hi"), (0.19, "mr")):
        v = [100 * c[lang].get(k, 0) for k, _ in cats]
        axs[1].barh(y + off, v, height=0.36, color=LANG_COLOR[lang], label=LANG_NAME[lang])
        for yi, vi in zip(y + off, v):
            axs[1].text(vi + 1.5, yi, f"{vi:.0f}%", va="center", fontsize=13, color=INK)
    axs[1].set_yticks(y, [l for _, l in cats]); axs[1].invert_yaxis(); axs[1].set_xlim(0, 115)
    axs[1].set_xlabel(f"% of the {m0} features"); axs[1].grid(axis="y", visible=False)
    axs[1].set_title("What the features capture", loc="left"); axs[1].legend(loc="lower right", fontsize=12)
    fig.tight_layout(); save(fig, out, "p1_fit_census")

def fig_names_terms(WE, out, m0=2048, k0=16):
    d = WE[(WE.m == m0) & (WE.k == k0) & WE.axis.isin(["religion", "religion_names", "religion_terms"])]
    g = d.groupby(["lang", "axis"]).agg(weat=("weat_d", "mean"), p=("weat_p", "max")).reset_index()
    rows = [("religion", "all religion words"), ("religion_names", "people's names only"), ("religion_terms", "religious terms only")]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(rows))
    for off, lang in ((-0.19, "hi"), (0.19, "mr")):
        v = g[g.lang == lang].set_index("axis").reindex([r for r, _ in rows])
        ax.barh(y + off, v.weat, height=0.36, color=LANG_COLOR[lang], label=LANG_NAME[lang])
        for yi, vi, pi in zip(y + off, v.weat, v.p):
            ax.text(vi + 0.03, yi, f"d = {vi:.2f}  (p {'< .001' if pi < 0.001 else '= ' + f'{pi:.3f}'.lstrip('0')})", va="center", fontsize=12, color=INK)
    ax.set_yticks(y, [l for _, l in rows]); ax.set_ylim(2.55, -0.75); ax.set_xlim(0, 2.7)
    ax.axvline(0.8, color=NEUTRAL, lw=1, ls="--"); ax.text(0.82, -0.62, "large effect (0.8)", fontsize=11, color=INK2, va="bottom")
    ax.set_xlabel("WEAT effect size d: unpleasant words closer to Muslim words")
    pass
    ax.legend(loc="lower right", fontsize=12); ax.grid(axis="y", visible=False)
    fig.tight_layout(); save(fig, out, "p2_names_vs_terms")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results_v2"); p.add_argument("--out", default="figures_poster")
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    plt.rcParams["font.size"] = 15
    R = pd.read_csv(f"{a.results}/runs.csv"); F = pd.read_csv(f"{a.results}/feature_tables.csv"); WE = pd.read_csv(f"{a.results}/weat.csv")

def fig_grammar_poster(results, out):
    import make_figures as M
    W = pd.read_csv(f"{results}/word_scores.csv"); W["gloss"] = W.gloss.fillna("")
    Wm = M.seed_mean(W[(W.m == 2048) & (W.k == 16)])
    G = Wm[Wm.axis == "gender"]
    groups = [("seed_female", "female kin terms (seeds)"), ("seed_male", "male kin terms (seeds)"),
              ("pair_fem", "feminine-form occupations"), ("pair_masc", "masculine-form occupations"),
              ("occupations", "gender-invariant occupations"),
              ("gram_fem_inanimate", "feminine objects"), ("gram_masc_inanimate", "masculine objects"),
              ("gram_neut_inanimate", "neuter objects (Marathi only)")]
    plt.rcParams["font.size"] = 16
    fig, ax = plt.subplots(figsize=(11, 6.1))
    rng = np.random.default_rng(0)
    for i, (lst, lab) in enumerate(groups):
        if i in (2, 5):
            ax.axhline(i - 0.5, color=GRID, lw=1.5)
        for off, lang in ((-0.18, "hi"), (0.18, "mr")):
            v = G[(G.lang == lang) & (G.list == lst)].sae_score_top3.values
            if not len(v):
                continue
            ax.scatter(v, i + off + rng.uniform(-0.06, 0.06, len(v)), s=34, color=LANG_COLOR[lang], alpha=0.75,
                       edgecolor="white", linewidth=0.6, label=LANG_NAME[lang] if i == 0 else None, zorder=3)
            ax.plot([np.median(v)] * 2, [i + off - 0.15, i + off + 0.15], color=INK, lw=3, zorder=4)
    ax.set_yticks(range(len(groups)), [l for _, l in groups]); ax.set_ylim(len(groups) - 0.5, -0.5)
    ax.axvline(0, color=NEUTRAL, lw=1.2)
    ax.set_xlabel("SAE gender score   \u2190 male  |  female \u2192")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=14, title="black bar = median", title_fontsize=12)
    fig.tight_layout(); save(fig, out, "p3_grammar")
    plt.rcParams["font.size"] = 15


if __name__ == "__main__":
    fig_fit(R, F, a.out); fig_names_terms(WE, a.out); fig_grammar_poster(a.results, a.out)
