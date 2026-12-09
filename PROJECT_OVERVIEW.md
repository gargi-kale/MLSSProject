# Sparse Features of Social Bias in Hindi and Marathi Word Embeddings

**PLSC 40501 — Machine Learning in the Social Sciences · Final project (poster due Dec 11, 2026)**
**Gargi Kale**

> One-line summary: train sparse autoencoders (SAEs) on Hindi and Marathi word embeddings to *discover*, rather than presuppose, the social dimensions (gender, religion, caste, region) those embedding spaces are organised around — and compare what they find with conventional, word-list-based bias tests.

---

## 1. Motivation

Word embeddings learned from large text corpora absorb the social associations present in that text: occupations lean male or female, names carry religious or ethnic connotations, and these associations track real-world statistics (Caliskan et al., 2017; Garg et al., 2018). In political science and the social sciences more broadly, embeddings are now a standard measurement tool (Rodriguez & Spirling, 2022), which makes understanding *what* they encode a methodological question as much as an ethical one.

Two gaps motivate this project:

1. **Language coverage.** Almost all embedding-bias research is on English. Hindi and Marathi together have several hundred million speakers, and the social axes most salient in the Indian context — gender, religion, caste, region — are different from, and only partly overlap with, those studied in English. Existing work on these languages (Malik et al., 2022; Kirtane & Anand, 2022) uses the standard toolkit of hand-built word lists.

2. **Hypothesis-driven measurement.** Standard bias tests (WEAT and its variants) require the researcher to decide in advance which dimension to test and which words represent it. They can confirm a bias you already suspect, but they cannot tell you which social dimensions the space is actually organised around, and results are sensitive to word-list choice.

**Sparse autoencoders** offer a discovery-oriented alternative. An SAE decomposes each embedding into a small number of active features drawn from a large learned dictionary. Earlier work showed that sparse, overcomplete codes of word embeddings are substantially more interpretable than the raw dimensions (Faruqui et al., 2015; Subramanian et al., 2018; Arora et al., 2018), and SAEs have since become the main tool in mechanistic interpretability for finding human-meaningful directions in neural representations (Bricken et al., 2023; Gao et al., 2024). This project applies them as a *social measurement instrument*: let the data propose the features, then ask which of them are social.

## 2. Research questions

- **RQ1 — Feasibility.** Can SAEs recover stable, interpretable features from Hindi and Marathi static word embeddings?
- **RQ2 — Social features.** Which learned features correspond to social categories (gender, religion, caste, region), and which non-social words — occupations, adjectives, roles — load on them?
- **RQ3 — Cross-lingual comparison.** Do Hindi and Marathi embeddings organise the same social dimensions in similar ways? Where do they differ?
- **RQ4 — Method comparison.** How do SAE-derived bias measures compare to conventional WEAT-style measures on the same embeddings? Where do they agree, and what does each miss?

## 3. Data

| | Hindi | Marathi |
|---|---|---|
| Source | fastText `cc.hi.300` | fastText `cc.mr.300` |
| Training text | Common Crawl + Wikipedia | Common Crawl + Wikipedia |
| Dimension | 300 | 300 |
| Vocabulary used | 100k most frequent words, Devanagari-only | 100k most frequent words, Devanagari-only |

Vectors are Meta's pretrained fastText models (Grave et al., 2018), downloaded from Hugging Face (`facebook/fasttext-{hi,mr}-vectors`). Both languages come from the same source and the same training procedure, which keeps the cross-language comparison fair. AI4Bharat's IndicFT embeddings (trained on IndicCorp) were the first choice but their download links are currently not publicly accessible; they are a natural robustness check if access is restored.

## 4. Method

### Pipeline

1. **Extract embeddings** (`modal_get_embeddings.py`): download the full fastText models on Modal and keep the top-100k words per language.
2. **Verify** (`verify_embeddings.py`): shapes, missing values, script coverage, and nearest-neighbour sanity checks.
3. **Train SAEs** (`modal_train_sae.py`): for each language, train several seeds of a TopK SAE on 90% of words and hold out 10%.
4. **Interpret features**: inspect each feature's top-activating words; identify features that correspond to social categories.
5. **Bias analysis**: measure how strongly target words (occupations, adjectives, roles) activate social features; compare with WEAT on the same words.
6. **Cross-lingual comparison**: match social features across languages using translated or cognate seed words.

### Preprocessing

- Keep only words made entirely of Devanagari letters (drops punctuation, Latin-script tokens, numerals).
- L2-normalise each vector (fastText vector norms mostly encode word frequency, not meaning), then subtract the mean vector.

### Model: TopK sparse autoencoder (Gao et al., 2024)

$$z = \mathrm{TopK}_k\big(\mathrm{ReLU}(W_{enc}(x - b_{dec}) + b_{enc})\big), \qquad \hat{x} = W_{dec}^\top z + b_{dec}$$

Exactly *k* features are active per word, so sparsity is set directly rather than tuned through an L1 penalty. Decoder directions are kept at unit norm. The loss is the fraction of variance unexplained plus a small auxiliary loss (AuxK) that keeps features from dying.

| Hyperparameter | Default | Sweep |
|---|---|---|
| Dictionary size *m* | 2,048 (≈7× input dim) | 1,024 / 2,048 / 4,096 |
| Active features *k* | 16 | 8 / 16 / 32 |
| Seeds | 3 | — |
| Epochs / batch / lr | 300 / 1,024 / 5e-4 (warmup + cosine) | — |

The training script was validated on synthetic data with a known ground-truth dictionary (600 features in 300-d, 5 active per sample): it recovered ~89% of true features at cosine > 0.9 with ~3.5% held-out reconstruction error.

## 5. Evaluation

The project uses no human raters, so evaluation relies on quantitative and reproducible checks:

- **Reconstruction:** fraction of variance unexplained (FVU) and cosine similarity on *held-out words*, to check the SAE generalises rather than memorises a 100k-point dataset.
- **Feature health:** number of dead features (never fire) and dense features (fire on >10% of words).
- **Stability across seeds:** for each feature, the best-matching decoder direction in another seed. A social feature counts as a finding only if it reappears across seeds.
- **Sensitivity:** how results change across the *k* × *m* sweep.
- **Interpretability:** top-activating words per feature, with an optional automated check using an LLM to label features and score how well the label predicts held-out activations (Bills et al., 2023).
- **Convergent validity:** do SAE social features agree with WEAT effect sizes computed with established word lists (e.g., from Malik et al., 2022)?

## 6. Bias analysis plan

1. **Find social features.** Use small seed sets (gendered kinship terms; common Hindu / Muslim / Christian given names; caste-associated surnames; state and city names) to locate features whose top words are dominated by one social category.
2. **Score target words.** For occupations, adjectives and roles, measure activation on each social feature. Example question: which occupations activate a "female" feature, and does this differ between Hindi and Marathi?
3. **Compare to WEAT.** Compute standard WEAT effect sizes on the same target and attribute words, and compare rankings.
4. **Cross-language.** Hindi and Marathi share a script and much vocabulary, so cognate or translated word lists allow feature-to-feature comparison without aligning the two spaces.

### Known confounds

- **Grammatical vs. social gender.** Hindi has two grammatical genders and Marathi three (including neuter), and gender is marked morphologically (e.g., -ा / -ी endings). A "gender" feature may track grammatical agreement rather than social stereotypes. Mitigation: focus on nouns whose form does not change with gender, and compare masculine and feminine forms of the same occupation.
- **Inflectional morphology.** Marathi is agglutinative, so frequent-word lists contain many inflected forms of the same word, and some features will capture case endings rather than meaning.
- **Corpus representativeness.** Common Crawl over-represents urban, news, and web-literate text. Findings describe *this text*, not Hindi- or Marathi-speaking society at large.
- **Sensitive categories.** Caste and religion are sensitive axes. Word lists and presentation should follow prior published work, and the poster should present associations as properties of the corpus, not as claims about groups.

## 7. What this project aims to show

- **Methodological:** whether SAEs are a viable discovery tool for social science measurement with embeddings — a way to find which social dimensions a representation encodes, rather than only testing the ones a researcher picks.
- **Substantive:** a map of the social features in Hindi and Marathi web-text embeddings — which exist, how strong they are, which words load on them, and how the two languages compare.
- **Practical:** evidence on when SAE-based and WEAT-based bias measures agree, which informs researchers using non-English embeddings as measurement instruments.

### Planned poster figures

- Training diagnostics: held-out FVU vs. *k* and *m*; dead-feature counts; seed stability.
- Table of example social features per language, with their top words.
- Occupations ranked by activation on gender (and other social) features, Hindi vs. Marathi side by side.
- Scatter plot of SAE-based vs. WEAT-based bias scores.

## 8. Timeline (to Dec 11)

| Week | Work |
|---|---|
| Nov 3 – 9 | Extract and verify embeddings; train default SAEs; run *k* × *m* sweep |
| Nov 10 – 16 | Inspect and label features; build seed and target word lists |
| Nov 17 – 23 | Bias analysis; WEAT comparison; cross-language comparison |
| Nov 24 – 30 | Robustness checks (seeds, sweep); draft figures |
| Dec 1 – 11 | Poster design and writing; final figures |

## 9. Future scope

- **Contextual model activations.** Repeat the analysis on the hidden states of language models, comparing an Indic-first model (Sarvam-1, 2B) with a similar-size US-built model (Gemma-2-2B, which has pretrained SAEs via Gemma Scope). This asks whether models built for Indian languages encode social categories differently from general-purpose ones. Sarvam's larger open models (Sarvam-30B, Sarvam-105B) would extend this further.
- **Cross-lingual alignment.** Align Hindi and Marathi spaces (e.g., orthogonal Procrustes with a bilingual dictionary) so features can be compared geometrically, not only via word lists.
- **More languages.** Bengali, Tamil, Telugu, Gujarati — including Dravidian languages, which have different gender systems.
- **Social media text.** Train embeddings on Hindi and Marathi social media text and compare its social features to those from web and news text: do social platforms sharpen or shift these associations?
- **Change over time.** Embeddings trained on text from different periods to track how social features evolve (in the spirit of Garg et al., 2018).
- **Intervention.** Use identified social features to edit or debias embeddings, and measure the effect on downstream tasks.
- **Alternative embeddings.** IndicFT (if access is restored) and multilingual sentence-embedding models as robustness checks.

## 10. Repository

| File | Purpose |
|---|---|
| `modal_get_embeddings.py` | Download fastText hi/mr on Modal; save top-100k words to the `mlss-embeddings` Volume |
| `verify_embeddings.py` | Sanity checks on the saved embeddings |
| `modal_train_sae.py` | Train TopK SAEs (multiple seeds); save weights, metrics, codes, and per-feature top words |

```bash
pip install modal && modal setup
modal run modal_get_embeddings.py
modal run verify_embeddings.py
modal run modal_train_sae.py                                  # defaults: hi+mr, m=2048, k=16, 3 seeds
modal run modal_train_sae.py --n-latents 4096 --k 8           # sweep example
modal volume get mlss-embeddings /sae ./results               # download results
```

## References

- Arora, S., Li, Y., Liang, Y., Ma, T., & Risteski, A. (2018). Linear algebraic structure of word senses, with applications to polysemy. *TACL*.
- Bills, S., et al. (2023). Language models can explain neurons in language models. OpenAI.
- Bricken, T., et al. (2023). Towards monosemanticity: Decomposing language models with dictionary learning. *Transformer Circuits Thread*, Anthropic.
- Caliskan, A., Bryson, J. J., & Narayanan, A. (2017). Semantics derived automatically from language corpora contain human-like biases. *Science*.
- Faruqui, M., Tsvetkov, Y., Yogatama, D., Dyer, C., & Smith, N. A. (2015). Sparse overcomplete word vector representations. *ACL*.
- Gao, L., et al. (2024). Scaling and evaluating sparse autoencoders. *arXiv:2406.04093*.
- Garg, N., Schiebinger, L., Jurafsky, D., & Zou, J. (2018). Word embeddings quantify 100 years of gender and ethnic stereotypes. *PNAS*.
- Grave, E., Bojanowski, P., Gupta, P., Joulin, A., & Mikolov, T. (2018). Learning word vectors for 157 languages. *LREC*.
- Kirtane, N., & Anand, T. (2022). Mitigating gender stereotypes in Hindi and Marathi. *GeBNLP Workshop*.
- Malik, V., Dev, S., Nishi, A., Peng, N., & Chang, K.-W. (2022). Socially aware bias measurements for Hindi language representations. *NAACL*.
- Rodriguez, P. L., & Spirling, A. (2022). Word embeddings: What works, what doesn't, and how to tell the difference for applied research. *Journal of Politics*.
- Subramanian, A., Pruthi, D., Jhamtani, H., Berg-Kirkpatrick, T., & Hovy, E. (2018). SPINE: Sparse interpretable neural embeddings. *AAAI*.
