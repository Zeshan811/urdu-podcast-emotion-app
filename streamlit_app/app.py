"""Urdu Podcast Emotion Analyzer (Streamlit app, Task 5).

Upload a CSV of a transcribed podcast episode (columns: start_s, transcript).
The app embeds every clip with a multilingual sentence encoder, predicts one of
12 emotions per clip with our trained MLP, and shows a table, emotion trends per
5-minute bin, and a per-clip timeline.
"""
import json
import os
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).parent / "model"))
BIN_MIN = 5
REQUIRED = ["start_s", "transcript"]
GROUP_COLORS = {"neutral": "#9e9e9e", "positive": "#2e7d32", "hostile": "#c62828", "distress": "#1565c0"}

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", page_icon="🎙️", layout="wide")


class MLP(nn.Module):
    """Same architecture as in the notebook: 768 -> 256 -> 12."""

    def __init__(self, d, n, h=256, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, n))

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading the text encoder and emotion model (first run only)...")
def load_models():
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    tok = AutoTokenizer.from_pretrained(cfg["encoder"])
    enc = AutoModel.from_pretrained(cfg["encoder"]).eval()
    sc = np.load(MODEL_DIR / "scaler.npz")
    mlp = MLP(cfg["dim"], len(cfg["labels"]), cfg.get("hidden", 256))
    mlp.load_state_dict(torch.load(MODEL_DIR / "emotion_mlp.pt", map_location="cpu"))
    mlp.eval()
    gen = None  # optional genre model (same encoder and scaler), used only if its weights are present
    if cfg.get("genres") and (MODEL_DIR / "genre_mlp.pt").exists():
        gen = MLP(cfg["dim"], len(cfg["genres"]), cfg.get("hidden", 256))
        gen.load_state_dict(torch.load(MODEL_DIR / "genre_mlp.pt", map_location="cpu"))
        gen.eval()
    return cfg, tok, enc, sc["mean"].astype(np.float32), sc["scale"].astype(np.float32), mlp, gen


@torch.no_grad()
def embed(texts, tok, enc, max_len, bar, bs=16):
    """Mean-pooled sentence embeddings, as in the notebook. Short texts batched together for speed."""
    order = np.argsort([len(t) for t in texts])
    out = []
    for i in range(0, len(texts), bs):
        batch = [texts[j] for j in order[i:i + bs]]
        b = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        h = enc(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1)).numpy())
        done = min(i + bs, len(texts))
        bar.progress(done / len(texts), text=f"Analysing clips: {done} / {len(texts)}")
    arr = np.vstack(out)
    res = np.empty_like(arr)
    res[order] = arr
    return res


def read_csv(file):
    try:
        return pd.read_csv(file, encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="cp1256")


def validate(df):
    """Return (clean dataframe, list of notes) or stop the app with a clear error."""
    notes = []
    df.columns = [str(c).strip() for c in df.columns]
    if "transcript" not in df.columns and "human_transcript" in df.columns:
        df = df.rename(columns={"human_transcript": "transcript"})
        notes.append("No `transcript` column found; using `human_transcript` instead.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"❌ Missing required column(s): **{', '.join(missing)}**.  \n"
                 f"The CSV must contain at least `start_s` (clip start time in seconds) and `transcript` "
                 f"(Urdu text of the clip). Columns found: {', '.join(df.columns) or 'none'}.")
        st.stop()
    df = df.copy()
    df["start_s"] = pd.to_numeric(df["start_s"], errors="coerce")
    bad = int(df["start_s"].isna().sum())
    if bad == len(df):
        st.error("❌ Column `start_s` has no numeric values. It must hold the clip start time in seconds.")
        st.stop()
    if bad:
        notes.append(f"{bad} row(s) with a non-numeric `start_s` were skipped.")
        df = df[df["start_s"].notna()]
    df["transcript"] = df["transcript"].fillna("").astype(str).str.strip()
    empty = int((df["transcript"] == "").sum())
    if empty:
        notes.append(f"{empty} clip(s) have an empty transcript; they are still shown but are usually predicted neutral.")
    if len(df) == 0:
        st.error("❌ The file has no usable rows.")
        st.stop()
    return df.sort_values("start_s").reset_index(drop=True), notes


def predict(df, adjust):
    cfg, tok, enc, mean, scale, mlp, gen = load_models()
    labels, groups = cfg["labels"], cfg["groups"]
    bar = st.progress(0.0, text="Starting...")
    t0 = time.time()
    E = embed(df["transcript"].tolist(), tok, enc, cfg.get("max_len", 256), bar)
    X = torch.tensor((E - mean) / scale, dtype=torch.float32)
    with torch.no_grad():
        P = torch.softmax(mlp(X), 1).numpy()
        # episode genre = average of the clip-level genre probabilities
        G = torch.softmax(gen(X), 1).numpy().mean(0) if gen is not None else None
    alpha = float(cfg.get("alpha", 0.0)) if adjust else 0.0
    if alpha > 0:  # prior correction: p(c) * prior(c)^alpha, renormalised
        P = P * np.asarray(cfg["prior"]) ** alpha
        P = P / P.sum(1, keepdims=True)
    bar.empty()
    out = pd.DataFrame({
        "minute": (df["start_s"] / 60).round(2),
        "start_s": df["start_s"],
        "emotion": [labels[i] for i in P.argmax(1)],
        "confidence": P.max(1).round(3),
        "transcript": df["transcript"],
    })
    out["group"] = out["emotion"].map(groups)
    genre = None if G is None else pd.Series(G, index=cfg["genres"]).sort_values(ascending=False)
    return out, time.time() - t0, alpha, genre


def trend_table(res, col, cats):
    t = res.assign(bin=(res["minute"] // BIN_MIN).astype(int))
    s = pd.crosstab(t["bin"], t[col], normalize="index").reindex(columns=cats, fill_value=0)
    s.index = [f"{b * BIN_MIN}-{(b + 1) * BIN_MIN}" for b in s.index]
    s.index.name = "minutes"
    return s


# ------------------------------------------------------------------ UI
st.title("🎙️ Urdu Podcast Emotion Analyzer")
st.markdown(
    "Upload the CSV of a transcribed podcast episode. The app predicts one of **12 emotions** for every clip "
    "from its Urdu text and shows how emotions change over the episode."
)

with st.sidebar:
    st.header("Settings")
    adjust = st.checkbox(
        "Correct for real emotion frequencies", value=True,
        help="The model was trained to treat all emotions as equally common, which overstates emotion in "
             "trends. This option re-weights its probabilities by how common each emotion was in the "
             "training data (prior correction, strength chosen on validation episodes).")
    view = st.radio("Trend view", ["4 emotion groups", "12 emotions"], index=0)
    st.markdown("---")
    st.caption(
        "**Model:** multilingual MPNet sentence embeddings + MLP (PyTorch), trained on human-labelled "
        "Urdu podcast clips.  \n**Test performance (12 classes, held-out episodes):** macro-F1 0.16, "
        "UAR 0.15 with the correction; macro-F1 0.15, UAR 0.20 without (chance UAR 0.08). Emotion is partly carried by tone of voice, which text cannot capture, so "
        "per-clip labels are indicative only.")

file = st.file_uploader("CSV file with columns `start_s` and `transcript`", type=["csv"])
if file is None:
    st.info("⬆️ Upload a CSV to start. Required columns: `start_s` (seconds) and `transcript` (Urdu text).")
    st.stop()

df, notes = validate(read_csv(file))
for n in notes:
    st.warning(n)
st.success(f"✅ File OK: {len(df)} clips, {df['start_s'].max() / 60:.1f} minutes.")

key = (file.name, file.size, adjust)
if st.session_state.get("key") != key:
    st.session_state["result"] = predict(df, adjust)
    st.session_state["key"] = key
res, secs, alpha_used, genre = st.session_state["result"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Clips", len(res))
c2.metric("Episode length", f"{res['minute'].max():.0f} min")
c3.metric("Processing time", f"{secs:.1f} s")
emo = res.loc[res["emotion"] != "neutral", "emotion"]
c4.metric("Most frequent emotion (excl. neutral)", emo.mode().iat[0] if len(emo) else "-")
if alpha_used:
    st.caption(f"Prior correction applied (alpha = {alpha_used}).")

if genre is not None:
    st.subheader(f"🏷️ Predicted genre: {genre.index[0]} ({genre.iat[0]:.0%})")
    top = genre.head(5).rename_axis("genre").reset_index(name="probability")
    st.altair_chart(
        alt.Chart(top).mark_bar().encode(
            x=alt.X("probability:Q", axis=alt.Axis(format="%"), title="average probability over clips"),
            y=alt.Y("genre:N", sort="-x", title=None),
            tooltip=["genre", alt.Tooltip("probability:Q", format=".1%")],
        ).properties(height=160),
        width="stretch",
    )
    st.caption("Episode genre = average of the clip-level genre probabilities (about 71% of held-out "
               "test episodes correct; economy talk shows are often confused with Politics/Business).")

st.subheader("📈 Emotion trends (share of clips per 5-minute bin)")
if view == "4 emotion groups":
    tt = trend_table(res, "group", list(GROUP_COLORS))
    color = alt.Color("emotion:N", scale=alt.Scale(domain=list(GROUP_COLORS), range=list(GROUP_COLORS.values())))
else:
    cfg = load_models()[0]
    tt = trend_table(res, "emotion", cfg["labels"])
    color = alt.Color("emotion:N", scale=alt.Scale(scheme="tableau20"))
long = tt.reset_index().melt("minutes", var_name="emotion", value_name="share")
order = list(tt.index)
st.altair_chart(
    alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("minutes:N", sort=order, title="minutes into the episode"),
        y=alt.Y("share:Q", title="share of clips", axis=alt.Axis(format="%")),
        color=color, tooltip=["minutes", "emotion", alt.Tooltip("share:Q", format=".0%")],
    ).properties(height=360),
    width="stretch",
)

st.subheader("🕒 Per-clip emotion timeline")
cfg = load_models()[0]
st.altair_chart(
    alt.Chart(res).mark_circle(size=70, opacity=0.8).encode(
        x=alt.X("minute:Q", title="minute"),
        y=alt.Y("emotion:N", sort=cfg["labels"], title=None),
        color=alt.Color("group:N", scale=alt.Scale(domain=list(GROUP_COLORS), range=list(GROUP_COLORS.values()))),
        tooltip=["minute", "emotion", "confidence", "transcript"],
    ).properties(height=380),
    width="stretch",
)

st.subheader("📋 Predicted emotion for every clip")
st.dataframe(res[["minute", "start_s", "emotion", "group", "confidence", "transcript"]],
             width="stretch", height=380)
st.download_button("⬇️ Download predictions (CSV)", res.to_csv(index=False).encode("utf-8-sig"),
                   file_name=f"emotions_{Path(file.name).stem}.csv", mime="text/csv")
