"""Extra compact figures for the 16:9 poster. Run: python poster_figures.py --results results_v2 --out figures_poster
Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 project."""
import argparse, collections, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_figures import HI, MR, INK, INK2, GRID, NEUTRAL, LANG_COLOR, LANG_NAME, feature_census, save

def fig_fit(R, F, out, m0=2048, k0=16, results="results_v3"):
    """Left: repeatability of each social feature across 3 runs. Right: feature census."""
    SP = pd.read_csv(f"{results}/seed_pairs.csv")
    d = SP[(SP.m == m0) & (SP.k == k0)]
    rep = d.groupby(["lang", "axis", "pole"]).decoder_cos.mean()
    rows = [("Muslim names", [("hi", "religion_names", "muslim"), ("mr", "religion_names", "muslim")]),
            ("Muslim terms", [("hi", "religion_terms", "muslim"), ("mr", "religion_terms", "muslim")]),
            ("Hindu names", [("hi", "religion_names", "hindu"), ("mr", "religion_names", "hindu")]),
            ("south India", [("hi", "region", "south")]),
            ("female", [("hi", "gender", "female"), ("mr", "gender", "female")]),
            ("male", [("hi", "gender", "male")]),
            ("dominant caste", [("hi", "caste", "dominant"), ("mr", "caste", "dominant")]),
            ("marginalised caste", [("hi", "caste", "marginalized")])]
    cols = {"hi": HI, "mr": MR}
    offs = {"hi": -0.13, "mr": 0.13}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1, 1.1]})
    a = axs[0]
    for i, (lab, keys) in enumerate(rows):
        for lang, axn, pole in keys:
            v = rep.get((lang, axn, pole))
            if v is None:
                continue
            a.scatter([v], [i + offs[lang]], s=90, color=cols[lang], edgecolor="white", linewidth=1.5, zorder=3)
    a.axvline(0.8, color=NEUTRAL, lw=1.2, ls="--")
    a.text(0.79, -0.62, "same feature", fontsize=11, color=INK2, va="center", ha="right")
    a.set_yticks(range(len(rows)), [r[0] for r in rows]); a.set_ylim(len(rows) - 0.5, -0.9)
    a.set_xlim(0, 1.04); a.set_xlabel("similarity across 3 runs (1 = identical)")
    a.set_title("Same feature in every run?", loc="left"); a.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=c, ms=9, label=LANG_NAME.get(l, "English")) for l, c in cols.items()],
             loc="upper left", fontsize=12)
    c = feature_census(F[F.lang.isin(["hi", "mr"])])
    cats = [("topical / mixed", "meaning\n(topics, names, places)"), ("stem", "forms of a\nsingle word"), ("suffix", "grammatical\nending")]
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
    fig, ax = plt.subplots(figsize=(8, 3.0))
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
    p = argparse.ArgumentParser(); p.add_argument("--results", default="results_v3"); p.add_argument("--out", default="figures_poster")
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
    fig, ax = plt.subplots(figsize=(11, 4.5))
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


def fig_repeat(results, out):
    """Seed-to-seed repeatability of each social feature (default SAE): cosine between the matched features of two seeds."""
    SP = pd.read_csv(f"{results}/seed_pairs.csv")
    SF = pd.read_csv(f"{results}/social_features.csv")
    d = SP[(SP.m == 2048) & (SP.k == 16)]
    rob = SF[SF["rank"] == 0].groupby(["lang", "axis", "pole"]).p_perm.apply(lambda x: (x < .05).mean())
    rows = [("religion_names", "muslim", "Muslim names"), ("religion_names", "hindu", "Hindu names"),
            ("religion_terms", "muslim", "Muslim terms"), ("religion_terms", "hindu", "Hindu terms"),
            ("region", "south", "south India"), ("region", "north", "north India"),
            ("gender", "female", "female"), ("gender", "male", "male"),
            ("caste", "dominant", "dominant caste"), ("caste", "marginalized", "marginalised caste")]
    plt.rcParams["font.size"] = 16
    fig, ax = plt.subplots(figsize=(11, 7.4))
    langs = [("hi", -0.22), ("mr", 0.0), ("en", 0.22)]
    cols = {"hi": HI, "mr": MR, "en": INK2}
    for i, (axn, pole, lab) in enumerate(rows):
        for lang, off in langs:
            v = d[(d.lang == lang) & (d.axis == axn) & (d.pole == pole)].decoder_cos.values
            if not len(v):
                continue
            sig = rob.get((lang, axn, pole), 0) >= 0.5
            ax.hlines(i + off, v.min(), v.max(), color=cols[lang], lw=2, alpha=0.35, zorder=2)
            ax.scatter([v.mean()], [i + off], s=80, facecolor=cols[lang] if sig else "white",
                       edgecolor=cols[lang], linewidth=2, zorder=3)
    ax.axvline(0.8, color=NEUTRAL, lw=1.2, ls="--")
    ax.text(0.81, -0.75, "same feature (0.8)", fontsize=13, color=INK2, va="bottom")
    ax.set_yticks(range(len(rows)), [r[2] for r in rows]); ax.set_ylim(len(rows) - 0.5, -0.8)
    for y in (1.5, 3.5, 5.5, 7.5):
        ax.axhline(y, color=GRID, lw=1.2)
    ax.set_xlim(0, 1.02); ax.set_xlabel("how similar the feature is across runs (1 = identical)")
    ax.set_title("Repeatability across 3 training runs", loc="left", fontsize=15)
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=c, ms=8, label=LANG_NAME.get(l, "English")) for l, c in cols.items()]
    h += [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK2, ms=9, mew=2, label="not robust (<50% of SAEs)")]
    h += [Line2D([], [], color=INK2, lw=2, alpha=0.35, label="range over the 3 runs (dot = average)")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.42, -0.13), ncol=3, fontsize=12.5)
    fig.tight_layout(); save(fig, out, "p4_repeat")
    plt.rcParams["font.size"] = 15


def fig_census_only(results, out, m0=2048, figsize=(11, 3.6), name="p1_census", labels=None):
    F = pd.read_csv(f"{results}/feature_tables.csv")
    c = feature_census(F[F.lang.isin(["hi", "mr"])])
    cats = [("topical / mixed", "meaning (topics, names, places)"), ("stem", "forms of a single word"), ("suffix", "grammatical ending")]
    if labels:
        cats = [(k, l) for (k, _), l in zip(cats, labels)]
    plt.rcParams["font.size"] = 16
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(3)
    for off, lang in ((-0.19, "hi"), (0.19, "mr")):
        v = [100 * c[lang].get(k, 0) for k, _ in cats]
        ax.barh(y + off, v, height=0.36, color=LANG_COLOR[lang], label=LANG_NAME[lang])
        for yi, vi in zip(y + off, v):
            ax.text(vi + 1, yi, f"{vi:.0f}%", va="center", fontsize=13, color=INK)
    ax.set_yticks(y, [l for _, l in cats]); ax.invert_yaxis(); ax.set_xlim(0, 108)
    ax.set_xlabel(f"% of the {m0} features"); ax.grid(axis="y", visible=False)
    ax.set_title("What the features capture", loc="left"); ax.legend(loc="lower right", fontsize=12)
    fig.tight_layout(); save(fig, out, name)


def fig_trust(results, out, m0=2048, k0=16):
    """One chart: found in % of 27 SAEs (x) vs same feature across runs (y). Top-right = reliable."""
    SF = pd.read_csv(f"{results}/social_features.csv"); SP = pd.read_csv(f"{results}/seed_pairs.csv")
    rob = SF[SF["rank"] == 0].groupby(["lang", "axis", "pole"]).p_perm.apply(lambda x: 100 * (x < .05).mean())
    rep = SP[(SP.m == m0) & (SP.k == k0)].groupby(["lang", "axis", "pole"]).decoder_cos.mean()
    pts = [  # (lang, axis, pole, label, (dx, dy, ha), x-jitter)
        ("hi", "religion_names", "muslim", "Muslim names", (-14, 0, "right"), -0.9),
        ("mr", "religion_terms", "muslim", None, None, 0.9),
        ("hi", "region", "south", "south India", (-12, 0, "right"), 0),
        ("hi", "caste", "dominant", "dominant caste", (0, -15, "center"), 0),
        ("hi", "caste", "marginalized", "marginalised caste", (-12, 8, "right"), 0),
        ("hi", "religion_names", "hindu", "Hindu names", (-12, 0, "right"), 0),
        ("hi", "gender", "female", "female", (-12, 0, "right"), 0),
        ("hi", "religion_terms", "muslim", "Muslim terms", (-12, -2, "right"), 0),
        ("hi", "gender", "male", "male", (12, 0, "left"), 0),
        ("mr", "gender", "female", "female", (12, 0, "left"), 0),
        ("mr", "caste", "dominant", "dominant caste", (12, 0, "left"), 0),
    ]
    plt.rcParams["font.size"] = 16
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.add_patch(plt.Rectangle((75, 0.8), 29, 0.25, color=LANG_COLOR["hi"], alpha=0.08, lw=0, zorder=0))
    for lang, axn, pole, lab, off, jit in pts:
        x, y = rob[(lang, axn, pole)] + jit, rep[(lang, axn, pole)]
        ax.scatter([x], [y], s=120, color=LANG_COLOR[lang], edgecolor="white", linewidth=1.8, zorder=3)
        if lab:
            ax.annotate(lab, (x, y), xytext=off[:2], textcoords="offset points", ha=off[2], va="center", fontsize=13.5, color=INK)
    ax.set_xlim(0, 104); ax.set_ylim(0, 1.07)
    ax.set_title("Found every time, and the same each run?", loc="left")
    ax.set_xlabel("how often the feature is found (% of 27 SAEs)")
    ax.set_ylabel("same feature across runs (1 = identical)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=LANG_COLOR[l], ms=10, label=LANG_NAME[l]) for l in ("hi", "mr")],
              loc="lower right", fontsize=13)
    fig.tight_layout(); save(fig, out, "p5_trust")
    plt.rcParams["font.size"] = 15


def fig_decomp(results, out, m0=2048, k0=16):
    """Where the WEAT effect lives: whole word vs SAE rebuild vs leftover vs the named social features only."""
    D = pd.read_csv(f"{results}/decomposition.csv"); WE = pd.read_csv(f"{results}/weat.csv")
    base = ["gender", "religion", "caste", "region"]
    D = D[(D.m == m0) & (D.k == k0) & D.axis.isin(base) & D.lang.isin(["hi", "mr"])]
    WE = WE[(WE.m == m0) & (WE.k == k0) & WE.axis.isin(base) & WE.lang.isin(["hi", "mr"])]
    per = D.groupby(["lang", "axis", "test"])[["original_d", "rebuilt_d", "leftover_d"]].mean()
    per["named"] = WE.groupby(["lang", "axis", "test"]).sae3_d.mean()
    cols = [("original_d", "whole word\n(standard WEAT)"), ("rebuilt_d", "SAE's rebuilt\nword (all features)"),
            ("leftover_d", "part the SAE\ncan't rebuild"), ("named", "named social\nfeatures only")]
    plt.rcParams["font.size"] = 16
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = np.arange(len(cols)); rng = np.random.default_rng(1)
    for off, lang in ((-0.19, "hi"), (0.19, "mr")):
        p = per.loc[lang]
        means = [p[c].mean() for c, _ in cols]
        ax.bar(x + off, means, width=0.36, color=LANG_COLOR[lang], label=LANG_NAME[lang], zorder=2)
        for xi, mv in zip(x + off, means):
            ax.text(xi, max(mv, 0) + 0.02, f"{mv:.2f}", ha="center", va="bottom", fontsize=13.5, color=INK)
    ax.axhline(0, color=INK2, lw=1); ax.set_ylim(-0.2, 1.08)
    ax.set_xticks(x, [l for _, l in cols]); ax.set_ylabel("WEAT effect size d\n(mean of 5 tests)")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper right", fontsize=13)
    fig.tight_layout(); save(fig, out, "p6_decomp")
    plt.rcParams["font.size"] = 15
