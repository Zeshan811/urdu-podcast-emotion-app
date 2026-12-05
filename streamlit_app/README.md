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

- A table with the predicted emotion, emotion group and confidence for every clip, downloadable as CSV.
- Emotion trends: the share of each emotion (or of 4 emotion groups) in every 5-minute bin.
- A per-clip emotion timeline.
- The predicted genre of the episode (average of the clip-level genre probabilities), if `model/genre_mlp.pt` is present.

## Model

- **Text encoder:** `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` with mean pooling (downloaded from Hugging Face on the first run).
- **Classifier:** an MLP (768 → 256 → 12) in PyTorch, trained on human-labelled clips with a class-balanced sampler and focal loss.
- **Genre classifier (optional):** an MLP (768 → 256 → 12 genres) on the same embeddings, trained with class-weighted cross-entropy.
- **Prior correction (optional, on by default):** probabilities are re-weighted by the training class frequencies, so that trends are not exaggerated.

Test performance of the shipped emotion model on held-out episodes (12 classes): macro-F1 0.16 and UAR 0.15 with the prior correction, macro-F1 0.15 and UAR 0.20 without it (chance UAR 0.08). The genre model gets about 71% of held-out episodes right.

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
