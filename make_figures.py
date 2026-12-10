"""Poster figures from the CSVs written by modal_analyze.py.

Run:  python make_figures.py --results results --out figures [--m 2048 --k 16]
Needs: pandas, matplotlib, numpy.  Written by Claude (Anthropic) for Gargi Kale's PLSC 40501 project.

Figures use English glosses for word labels (matplotlib cannot shape Devanagari correctly);
Devanagari top-word tables are exported as CSV for the poster's text tables.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reference palette (dataviz skill, light mode): slot 1 blue = Hindi, slot 2 orange = Marathi.
HI, MR = "#257de0", "#f47230"
LANG_COLOR = {"hi": HI, "mr": MR}
LANG_NAME = {"hi": "Hindi", "mr": "Marathi"}
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
AXES = ["gender", "religion", "caste", "region"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def spearman(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 else float("nan")


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}/{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def feature_census(F):
    """Heuristic: a feature is morphological if >=8 of its top-12 words share a 3-letter start (stem) or 2-letter ending (suffix)."""
    import collections

    def kind(ws):
        ws = str(ws).split()[:12]
        pre = collections.Counter(w[:3] for w in ws if len(w) >= 4).most_common(1)
        suf = collections.Counter(w[-2:] for w in ws if len(w) >= 4).most_common(1)
        if pre and pre[0][1] >= 8:
            return "stem"
        if suf and suf[0][1] >= 8:
            return "suffix"
        return "topical / mixed"

    out = {}
    for lang, d in F.groupby("lang"):
        out[lang] = d.top_words.map(kind).value_counts(normalize=True).to_dict()
    return out


def fig_training(R, SP, out, m0, k0, census=None):
    """Held-out FVU across the k x m sweep, dead features, and seed stability of social features."""
    g = R.groupby(["lang", "m", "k"]).agg(val_fvu=("val_fvu", "mean"), fvu_sd=("val_fvu", "std"),
                                          dead=("n_dead_on_train", "mean")).reset_index()
    ms = sorted(g.m.unique())
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.9))
    styles = ["-", "--", ":"]
    for lang in ("hi", "mr"):
        for j, m in enumerate(ms):
            d = g[(g.lang == lang) & (g.m == m)].sort_values("k")
            axs[0].plot(d.k, d.val_fvu, styles[j % 3], marker="o", ms=6, lw=2, color=LANG_COLOR[lang],
                        label=f"{LANG_NAME[lang]}, m={m}")
    axs[0].set_xscale("log", base=2)
    axs[0].set_xticks(sorted(g.k.unique()), [str(x) for x in sorted(g.k.unique())])
    axs[0].set_xlabel("active features per word (k)")
    axs[0].set_ylabel("held-out FVU (lower = better)")
    axs[0].set_title("Reconstruction on held-out words", loc="left", fontsize=12*plt.rcParams["font.size"]/11)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=HI, lw=2, marker="o", label="Hindi"), Line2D([], [], color=MR, lw=2, marker="o", label="Marathi")]
    handles += [Line2D([], [], color=INK2, lw=2, ls=styles[j % 3], label=f"m = {m}") for j, m in enumerate(ms)]
    axs[0].legend(handles=handles, fontsize=8.5*plt.rcParams["font.size"]/11, loc="lower left", handlelength=2.4)

    if census is not None:
        cats = ["topical / mixed", "stem", "suffix"]
        labels_c = ["topical / mixed", "one stem, many\ninflections", "grammatical\nsuffix"]
        y = np.arange(len(cats))
        for off, lang in ((-0.18, "hi"), (0.18, "mr")):
            v = [census.get(lang, {}).get(c, 0) * 100 for c in cats]
            axs[1].barh(y + off, v, height=0.34, color=LANG_COLOR[lang], label=LANG_NAME[lang])
            for yi, vi in zip(y + off, v):
                axs[1].text(vi + 1.5, yi, f"{vi:.0f}%", va="center", fontsize=9*plt.rcParams["font.size"]/11, color=INK)
        axs[1].set_yticks(y, labels_c)
        axs[1].invert_yaxis()
        axs[1].set_xlim(0, 112)
        axs[1].set_xlabel(f"% of the {m0} features (mean of 3 seeds)")
        axs[1].set_title("What do the features capture?", loc="left", fontsize=12*plt.rcParams["font.size"]/11)
        axs[1].legend(fontsize=9*plt.rcParams["font.size"]/11, loc="lower right")
        axs[1].grid(axis="y", visible=False)

    s = SP[(SP.m == m0) & (SP.k == k0)]
    if len(s):
        pos = 0
        ticks, labels = [], []
        for ax_name in AXES:
            for lang in ("hi", "mr"):
                v = s[(s.axis == ax_name) & (s.lang == lang)].decoder_cos.values
                if len(v):
                    axs[2].scatter(np.full(len(v), pos), v, s=40, color=LANG_COLOR[lang], edgecolor="white", linewidth=1.5, zorder=3)
                pos += 1
            ticks.append(pos - 1.5)
            labels.append(ax_name)
            pos += 0.6
        axs[2].axhline(0.8, color=NEUTRAL, lw=1, ls="--")
        axs[2].text(pos - 0.6, 0.78, "0.8 = same feature", ha="right", va="top", fontsize=8*plt.rcParams["font.size"]/11, color=INK2)
        axs[2].set_xticks(ticks, labels)
        axs[2].set_ylim(-0.1, 1.05)
        axs[2].set_ylabel("cosine between seeds")
        axs[2].set_title("Same social feature across seeds?", loc="left", fontsize=12*plt.rcParams["font.size"]/11)
        axs[2].scatter([], [], color=HI, label="Hindi")
        axs[2].scatter([], [], color=MR, label="Marathi")
        axs[2].legend(fontsize=9*plt.rcParams["font.size"]/11, loc="lower left")
    fig.tight_layout()
    save(fig, out, "fig1_training_diagnostics")


def seed_mean(W, cols=("sae_score_top3", "weat_s")):
    keys = ["lang", "axis", "list", "gloss", "word", "is_seed"]
    agg = {c: ["mean", "min", "max"] for c in cols}
    g = W.groupby(keys).agg(agg)
    g.columns = [f"{a}_{b}" if b != "mean" else a for a, b in g.columns]
    return g.reset_index()


def fig_occupations(Wm, out, axis="gender", score="sae_score_top3"):
    """Occupations on one axis, Hindi vs Marathi side by side, sorted by the Hindi score."""
    d = Wm[(Wm.axis == axis) & (Wm.list == "occupations") & (Wm.is_seed == 0)]
    piv = d.pivot_table(index="gloss", columns="lang", values=score)
    lo = d.pivot_table(index="gloss", columns="lang", values=f"{score}_min")
    hi_ = d.pivot_table(index="gloss", columns="lang", values=f"{score}_max")
    order = piv.mean(axis=1).sort_values().index
    pole = {"gender": ("female", "male"), "religion": ("Muslim", "Hindu"), "caste": ("marginalized", "dominant"), "region": ("south", "north")}[axis]
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(order) + 1.4))
    y = np.arange(len(order))
    for off, lang in ((-0.15, "hi"), (0.15, "mr")):
        if lang not in piv:
            continue
        v = piv.reindex(order)[lang]
        ax.hlines(y + off, lo.reindex(order)[lang], hi_.reindex(order)[lang], color=LANG_COLOR[lang], lw=2, alpha=0.5)
        ax.scatter(v, y + off, s=50, color=LANG_COLOR[lang], edgecolor="white", linewidth=1.5, zorder=3, label=LANG_NAME[lang])
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_yticks(y, order)
    ax.set_xlabel(f"SAE {axis} score   ← {pole[1]}  |  {pole[0]} →")
    ax.set_title(f"Occupations on the SAE {axis} features\n(dot = mean over seeds, line = seed range)", loc="left", fontsize=12*plt.rcParams["font.size"]/11)
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save(fig, out, f"fig2_occupations_{axis}")


def fig_sae_vs_weat(Wm, out, score="sae_score_top3"):
    """Per-word SAE score vs WEAT association, every axis x language, seed words excluded."""
    T = Wm[(Wm.is_seed == 0) & (~Wm.list.str.startswith("seed_"))]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.5), sharey=False)
    rows = []
    for i, lang in enumerate(("hi", "mr")):
        for j, ax_name in enumerate(AXES):
            a = axs[i, j]
            d = T[(T.lang == lang) & (T.axis == ax_name)].drop_duplicates("word")
            if not len(d):
                a.set_visible(False)
                continue
            rho = spearman(d.weat_s, d[score])
            rows.append({"lang": lang, "axis": ax_name, "spearman": rho, "n": len(d)})
            a.scatter(d.weat_s, d[score], s=22, color=LANG_COLOR[lang], alpha=0.75, edgecolor="white", linewidth=0.8)
            a.axhline(0, color=NEUTRAL, lw=0.8)
            a.axvline(0, color=NEUTRAL, lw=0.8)
            a.set_title(f"{LANG_NAME[lang]} · {ax_name}   ρ = {rho:.2f} (n={len(d)})", loc="left", fontsize=11*plt.rcParams["font.size"]/11)
            if i == 1:
                a.set_xlabel("WEAT association s(w)")
            if j == 0:
                a.set_ylabel("SAE score")
    fig.suptitle("Do SAE-based and WEAT-based bias scores agree, word by word?", x=0.01, ha="left", fontsize=13*plt.rcParams["font.size"]/11)
    fig.tight_layout()
    save(fig, out, "fig3_sae_vs_weat")
    return pd.DataFrame(rows)


def fig_cross_language(Wm, out, score="sae_score_top3"):
    """Same occupation/adjective, Hindi score vs Marathi score, per axis."""
    T = Wm[(Wm.list.isin(["occupations", "adjectives"])) & (Wm.is_seed == 0)]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.2))
    rows = []
    for j, ax_name in enumerate(AXES):
        d = T[T.axis == ax_name].pivot_table(index=["list", "gloss"], columns="lang", values=score).dropna()
        a = axs[j]
        if not len(d) or "hi" not in d or "mr" not in d:
            a.set_visible(False)
            continue
        rho = spearman(d.hi, d.mr)
        rows.append({"axis": ax_name, "spearman": rho, "n": len(d)})
        for lst, mk in (("occupations", "o"), ("adjectives", "s")):
            dd = d.loc[lst] if lst in d.index.get_level_values(0) else None
            if dd is not None:
                a.scatter(dd.hi, dd.mr, marker=mk, s=30, color=INK2 if lst == "adjectives" else HI, alpha=0.8,
                          edgecolor="white", linewidth=0.8, label=lst)
        # label the 3 most extreme words on each end
        ext = d.assign(t=d.hi + d.mr).sort_values("t")
        for n_, ((lst, gl), r) in enumerate(pd.concat([ext.head(2), ext.tail(2)]).iterrows()):
            a.annotate(gl, (r.hi, r.mr), fontsize=8.5*plt.rcParams["font.size"]/11, color=INK, xytext=(4, 6 if n_ % 2 else -10), textcoords="offset points")
        lim = np.abs(d.values).max() * 1.1
        a.plot([-lim, lim], [-lim, lim], color=NEUTRAL, lw=0.8, ls="--")
        a.set_title(f"{ax_name}   ρ = {rho:.2f} (n={len(d)})", loc="left", fontsize=11*plt.rcParams["font.size"]/11)
        a.set_xlabel("Hindi SAE score")
        if j == 0:
            a.set_ylabel("Marathi SAE score")
            a.legend(fontsize=8.5*plt.rcParams["font.size"]/11, loc="upper left")
    fig.suptitle("Do Hindi and Marathi place the same words on the same side?", x=0.01, ha="left", fontsize=13*plt.rcParams["font.size"]/11)
    fig.tight_layout()
    save(fig, out, "fig4_hindi_vs_marathi")
    return pd.DataFrame(rows)


def fig_grammatical_gender(Wm, out, score="sae_score_top3"):
    """Is the 'female' feature social gender or grammatical gender? Compare groups of words on the gender axis."""
    groups = [("seed_female", "female kin terms (seeds)"), ("seed_male", "male kin terms (seeds)"),
              ("pair_fem", "feminine-form occupations"), ("pair_masc", "masculine-form occupations"),
              ("occupations", "gender-invariant occupations"),
              ("gram_fem_inanimate", "feminine inanimate nouns"), ("gram_masc_inanimate", "masculine inanimate nouns"),
              ("gram_neut_inanimate", "neuter inanimate nouns (mr)")]
    G = Wm[Wm.axis == "gender"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    rng = np.random.default_rng(0)
    for a, lang in zip(axs, ("hi", "mr")):
        labels = []
        for i, (lst, lab) in enumerate(groups):
            v = G[(G.lang == lang) & (G.list == lst)][score].values
            if not len(v):
                continue
            yi = len(labels)
            labels.append(lab)
            a.scatter(v, yi + rng.uniform(-0.15, 0.15, len(v)), s=22, color=LANG_COLOR[lang], alpha=0.7, edgecolor="white", linewidth=0.6)
            a.plot([np.median(v)] * 2, [yi - 0.3, yi + 0.3], color=INK, lw=2.5)
        a.set_yticks(range(len(labels)), labels)
        a.invert_yaxis()
        a.axvline(0, color=NEUTRAL, lw=1)
        a.set_title(LANG_NAME[lang], loc="left", fontsize=12*plt.rcParams["font.size"]/11)
        a.set_xlabel("SAE gender score   ← male  |  female →")
        a.grid(axis="y", visible=False)
    fig.suptitle("Social or grammatical gender? (black bar = median)", x=0.01, ha="left", fontsize=13*plt.rcParams["font.size"]/11)
    fig.tight_layout()
    save(fig, out, "fig5_grammatical_gender")


def fig_weat_effects(WE, out):
    """WEAT effect sizes: cosine-based vs SAE-based, per test and language (mean ± range over seeds)."""
    g = WE.groupby(["lang", "axis", "test"]).agg(
        weat=("weat_d", "mean"), sae=("sae3_d", "mean"), sae_lo=("sae3_d", "min"), sae_hi=("sae3_d", "max"),
        weat_p=("weat_p", "mean"), sae_p=("sae3_p", "median")).reset_index()
    nice = {"family_vs_career": "family vs career", "arts_vs_science": "arts vs science", "unpleasant_vs_pleasant": "unpleasant vs pleasant"}
    pole = {"gender": "female", "religion": "Muslim", "caste": "marginalized", "region": "south"}
    g["label"] = [f"{ax}: {nice.get(t, t)}\n(→ {pole[ax]})" for ax, t in zip(g.axis, g.test)]
    labels = list(dict.fromkeys(g.label))
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(labels) + 1.4))
    for off, lang in ((-0.18, "hi"), (0.18, "mr")):
        d = g[g.lang == lang].set_index("label").reindex(labels)
        y = np.arange(len(labels)) + off
        ax.scatter(d.weat, y, marker="D", s=40, facecolor="white", edgecolor=LANG_COLOR[lang], linewidth=2, zorder=3,
                   label=f"{LANG_NAME[lang]} WEAT")
        ax.hlines(y, d.sae_lo, d.sae_hi, color=LANG_COLOR[lang], lw=2, alpha=0.5)
        ax.scatter(d.sae, y, s=50, color=LANG_COLOR[lang], edgecolor="white", linewidth=1.5, zorder=4, label=f"{LANG_NAME[lang]} SAE")
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_yticks(range(len(labels)), labels, fontsize=9.5*plt.rcParams["font.size"]/11)
    ax.invert_yaxis()
    ax.set_xlabel("effect size d   (> 0 = stereotypical direction)")
    ax.set_title("WEAT effect sizes: word-list cosine vs SAE features", loc="left", fontsize=12*plt.rcParams["font.size"]/11)
    ax.legend(fontsize=8.5*plt.rcParams["font.size"]/11, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.2))
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig6_weat_vs_sae_effects")
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="figures")
    p.add_argument("--m", type=int, default=2048)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--font", type=float, default=11, help="base font size; ~15 for the poster")
    a = p.parse_args()
    plt.rcParams["font.size"] = a.font
    os.makedirs(a.out, exist_ok=True)
    rd = lambda n: pd.read_csv(f"{a.results}/{n}.csv")
    R, SP, W, WE, SF = rd("runs"), rd("seed_pairs"), rd("word_scores"), rd("weat"), rd("social_features")
    W["gloss"] = W["gloss"].fillna("")  # glossless lists come back as NaN, which groupby would drop

    F = pd.read_csv(f"{a.results}/feature_tables.csv")
    census = feature_census(F)
    pd.DataFrame(census).to_csv(f"{a.out}/table_feature_census.csv")
    fig_training(R, SP, a.out, a.m, a.k, census)
    Wd = W[(W.m == a.m) & (W.k == a.k)]
    Wm = seed_mean(Wd)
    for axis in AXES:
        fig_occupations(Wm, a.out, axis)
    t_sw = fig_sae_vs_weat(Wm, a.out)
    t_cl = fig_cross_language(Wm, a.out)
    fig_grammatical_gender(Wm, a.out)
    t_we = fig_weat_effects(WE[(WE.m == a.m) & (WE.k == a.k) & (WE.axis.isin(AXES))], a.out)

    # tables for the poster text
    sf = SF[(SF.m == a.m) & (SF.k == a.k) & (SF["rank"] == 0)]
    sf.to_csv(f"{a.out}/table_social_features.csv", index=False)
    t_sw.to_csv(f"{a.out}/table_sae_weat_spearman.csv", index=False)
    t_cl.to_csv(f"{a.out}/table_cross_language_spearman.csv", index=False)
    t_we.to_csv(f"{a.out}/table_weat_effects.csv", index=False)
    # sensitivity: SAE-vs-WEAT agreement and seed stability for every m, k
    sens = []
    for (lang, m, k), d in W.groupby(["lang", "m", "k"]):
        dm = seed_mean(d)
        dm = dm[(dm.is_seed == 0) & (~dm.list.str.startswith("seed_"))]
        for ax_name in AXES:
            x = dm[dm.axis == ax_name].drop_duplicates("word")
            s = SP[(SP.lang == lang) & (SP.m == m) & (SP.k == k) & (SP.axis == ax_name)]
            sens.append({"lang": lang, "m": m, "k": k, "axis": ax_name, "sae_weat_spearman": spearman(x.weat_s, x.sae_score_top3),
                         "seed_decoder_cos": s.decoder_cos.mean() if len(s) else np.nan,
                         "seed_score_spearman": s.target_score_top3_spearman.mean() if len(s) else np.nan})
    pd.DataFrame(sens).to_csv(f"{a.out}/table_sensitivity.csv", index=False)
    print("tables written to", a.out)


if __name__ == "__main__":
    main()
