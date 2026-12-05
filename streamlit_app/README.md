# Urdu Podcast Emotion Analyzer

A Streamlit app for the Deep Learning course project (Task 5). Upload the CSV of a transcribed Urdu podcast episode. The app predicts one of 12 emotions for every clip and shows how emotions change over the episode.

## Input

A CSV with at least these columns:

| Column | Meaning |
|---|---|
| `start_s` | Start time of the clip in seconds |
| `transcript` | Urdu text of the clip |

If a column is missing, the app shows an error naming it. A file with `human_transcript` instead of `transcript` is also accepted.

## Output

The results are shown in five tabs:

| Tab | What it shows |
|---|---|
| Overview | Number of clips, episode length, predicted genre, the share of the 4 emotion groups (neutral, positive, hostile, distress) and of all 12 emotions |
| 5-min Trends | A 100% stacked bar for every 5-minute part of the episode (4 groups or 12 emotions), with the number of clips above each bar, plus the most emotional and the calmest part |
| Timeline | One dot per clip: when it was said and which emotion was predicted |
| Genre | The predicted genre by two methods (average probability and majority vote of the clips) and the scores of all 12 genres. Shown only if `model/genre_mlp.pt` is present |
| All clips | A table of every clip with its emotion, group and confidence, a filter by emotion, and a CSV download |

## Model

- **Text encoder:** `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` with mean pooling (downloaded from Hugging Face on the first run).
- **Classifier:** an MLP (768 → 256 → 12) in PyTorch, trained on human-labelled clips with a class-balanced sampler and focal loss.
- **Genre classifier (optional):** an MLP (768 → 256 → 12 genres) on the same embeddings, trained with class-weighted cross-entropy.
- **Prior correction (optional, on by default):** probabilities are re-weighted by the training class frequencies, so that trends are not exaggerated.

Test performance of the shipped emotion model on held-out episodes (12 classes): macro-F1 0.16 and UAR 0.15 with the prior correction, macro-F1 0.15 and UAR 0.20 without it (chance UAR 0.08). The genre model gets 41 of 59 held-out test episodes (about 70%) right.

## Files

```
app.py              the app
requirements.txt    Python packages (CPU-only PyTorch)
model/config.json   encoder name, labels, genres, class prior, alpha
model/emotion_mlp.pt  trained MLP weights
model/scaler.npz    feature standardisation (training-set mean and scale)
model/genre_mlp.pt  trained genre MLP weights (optional)
```

This repository holds only code and trained weights. No project data, audio or labels are included.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
