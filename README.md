# Emotion, Genre, and Time Trends in Urdu Podcasts

Deep Learning course project, Phase 2, by **Zeshan** and **Shahzain**.

We recognise 12 emotions and 12 genres from the transcripts of 48,458 clips in 297 Urdu podcast episodes, using human labels only. We also study how emotions change over an episode. A Streamlit app shows the results for any new episode.

**Live app:** https://urdu-podcast-emotion-app-jkxadu9cb7hyd59f4gtkvq.streamlit.app/

## Repository contents

| Folder | Contents |
|---|---|
| `streamlit_app/` | The app (`app.py`), trained model weights (`model/`), `requirements.txt` and its own README |
| `notebook/` | `dlp-project-final.ipynb`: the full project notebook with outputs (run top to bottom on Kaggle, Tesla T4) |
| `figures/` | All result figures produced by the notebook |

The project data (CSV files and audio) are **not** included, following the course data-use rule.

## Method in short

- **Embeddings:** two frozen multilingual encoders, `xlm-roberta-base` and `paraphrase-multilingual-mpnet-base-v2`, with mean pooling.
- **Classifiers:** logistic regression and an MLP (768 → 256 → classes) in PyTorch.
- **Advanced component (own code):** imbalance-robust training with weighted cross-entropy, focal loss and a class-balanced sampler (configurations A–F).
- **Evaluation:** episode-independent split within each genre (207 / 31 / 59 episodes), macro-F1 and UAR, 3 seeds per model.
- **Trends:** shares of 4 emotion groups (neutral, positive, hostile, distress) per 5-minute bin, transition matrices and permutation tests.

## Main results (test episodes)

| Task | Result |
|---|---|
| Emotion, 12 classes | macro-F1 **0.165**, UAR **0.209** (majority baseline 0.065 / 0.083) |
| Emotion, 4 groups | macro-F1 0.375, UAR 0.423 |
| Rare emotions | class weighting raises rare-class recall from 0.019 to 0.125; focal loss alone does not help |
| Genre | 71% of episodes correct (clip-level macro-F1 0.39) |
| Trends | genres differ in *how much* emotion they contain (p = 0.0014), not in *how* it develops (p = 0.16) |
| App | a prior correction cuts the error of predicted trends from 0.212 to 0.139 |

## Figures

| File | Shows |
|---|---|
| `task1_ae_embeddings.png` | 2-D autoencoder map of the embeddings, by emotion and genre |
| `task2_architecture_ablation.png` | Network ablation: 9 MLP variants |
| `task2_emotion_confusion.png` | Emotion confusion matrix of the best model |
| `task3_genre_confusion.png` | Genre confusion matrix |
| `task4_trends_4groups.png` | Emotion-group trends per genre, mean ± 95% CI |
| `task4_trends_12emotions.png` | Share of each emotion per 5-minute bin and genre |
| `task4_transitions.png` | Emotion-transition matrices per genre |
| `task4_most_different_pair.png` | Politics vs Showbiz trends |
| `task4_human_vs_model_trends.png` | Human vs model trends on test episodes |
| `task5_trends_prior_corrected.png` | Trends after the prior correction |
| `app_screenshot.png` | The app on a held-out test episode |

## Run the app locally

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

Upload a CSV with the columns `start_s` (clip start in seconds) and `transcript` (Urdu text). On first start the app downloads the MPNet encoder (about 1.1 GB).

## Run the notebook

The notebook was run on Kaggle with a Tesla T4 GPU. It reads the course dataset from `/kaggle/input/datasets/zeshanvohra/finaldatapodcast`. The dataset is not public, so set `DATA_ROOT` in the data cells to your own copy.
