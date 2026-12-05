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
GROUP_INFO = {  # icon, members
    "neutral":  ("⚪", "neutral"),
    "positive": ("🟢", "happy · excited · hopeful · surprise"),
    "hostile":  ("🔴", "anger · contempt · disgust · sarcastic"),
    "distress": ("🔵", "sad · fear · sympathetic"),
}
# each emotion gets a shade of its group's colour, ordered by group
EMO_COLORS = {
    "neutral": "#9e9e9e",
    "happy": "#2e7d32", "excited": "#66bb6a", "hopeful": "#a5d6a7", "surprise": "#1b5e20",
    "anger": "#c62828", "contempt": "#e57373", "disgust": "#7f0000", "sarcastic": "#ff8a65",
    "sad": "#1565c0", "fear": "#0d2c6b", "sympathetic": "#64b5f6",
}
MIN_CLIPS_BIN = 5   # bins with fewer clips are marked as unreliable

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
        Gc = torch.softmax(gen(X), 1).numpy() if gen is not None else None   # clip-level genre probabilities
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
    genre = None
    if Gc is not None:  # two ways to get one genre per episode, as in the notebook (cell 10)
        names = cfg["genres"]
        genre = {"avg": pd.Series(Gc.mean(0), index=names).sort_values(ascending=False),
                 "votes": pd.Series(np.bincount(Gc.argmax(1), minlength=len(names)), index=names)
                            .sort_values(ascending=False)}
    return out, time.time() - t0, alpha, genre


def bin_counts(res, col, cats):
    """Clips per 5-minute bin and category -> long table with count, n (clips in the bin) and share."""
    t = res.assign(bin=(res["minute"] // BIN_MIN).astype(int))
    c = pd.crosstab(t["bin"], t[col]).reindex(columns=cats, fill_value=0)
    c = c.reindex(range(c.index.min(), c.index.max() + 1), fill_value=0)      # keep empty bins visible
    n = c.sum(axis=1)
    long = c.reset_index().melt("bin", var_name="emotion", value_name="count")
    long["n"] = long["bin"].map(n)
    long["share"] = np.where(long["n"] > 0, long["count"] / long["n"].clip(lower=1), 0.0)
    long["minutes"] = long["bin"].map(lambda b: f"{b * BIN_MIN}–{(b + 1) * BIN_MIN}")
    long["order"] = long["emotion"].map({e: k for k, e in enumerate(cats)})
    return long, n


def color_scale(cats):
    pal = GROUP_COLORS if set(cats) <= set(GROUP_COLORS) else EMO_COLORS
    return alt.Scale(domain=list(cats), range=[pal[c] for c in cats])


# ------------------------------------------------------------------ UI
st.title("🎙️ Urdu Podcast Emotion Analyzer")
st.markdown(
    "Upload the CSV of a transcribed podcast episode. The app predicts one of **12 emotions** for every clip "
    "from its Urdu text, shows how emotions change over the episode, and predicts the episode's **genre**."
)

with st.sidebar:
    st.header("Settings")
    adjust = st.checkbox(
        "Correct for real emotion frequencies", value=True,
        help="The model was trained to treat all emotions as equally common, which overstates emotion in "
             "trends. This option re-weights its probabilities by how common each emotion was in the "
             "training data (prior correction, strength chosen on validation episodes).")
    st.markdown("---")
    st.caption(
        "**Model:** multilingual MPNet sentence embeddings + MLP (PyTorch), trained on human-labelled "
        "Urdu podcast clips.  \n**Test performance (12 classes, held-out episodes):** macro-F1 0.16, "
        "UAR 0.15 with the correction; macro-F1 0.15, UAR 0.20 without (chance UAR 0.08). Emotion is "
        "partly carried by tone of voice, which text cannot capture, so per-clip labels are indicative only.")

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
cfg = load_models()[0]
LABELS = cfg["labels"]
EMO_ORDER = [e for e in EMO_COLORS if e in LABELS]          # emotions ordered by group
GROUPS = list(GROUP_COLORS)

tab_over, tab_trend, tab_time, tab_genre, tab_clips = st.tabs(
    ["📊 Overview", "📈 5-min Trends", "🕒 Timeline", "🏷️ Genre", "📋 All clips"])

# ------------------------------------------------------------------ 1. Overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clips", len(res))
    c2.metric("Episode length", f"{res['minute'].max():.0f} min")
    c3.metric("Processing time", f"{secs:.1f} s")
    c4.metric("Predicted genre", genre["avg"].index[0] if genre else "-")
    if alpha_used:
        st.caption(f"Prior correction applied (alpha = {alpha_used}).")

    st.subheader("Emotion groups in this episode")
    gshare = res["group"].value_counts(normalize=True).reindex(GROUPS, fill_value=0)
    for col, g in zip(st.columns(4), GROUPS):
        icon, members = GROUP_INFO[g]
        col.metric(f"{icon} {g.capitalize()}", f"{gshare[g]:.0%}")
        col.caption(members)
    st.caption("The 12 emotions are merged into 4 groups. Groups are more reliable than single emotions "
               "(test macro-F1 0.375 for 4 groups vs 0.165 for 12 emotions), because the model often "
               "confuses neighbouring emotions such as contempt and sarcastic.")

    st.subheader("Share of each emotion in the whole episode")
    prof = (res["emotion"].value_counts().reindex(EMO_ORDER, fill_value=0)
            .rename_axis("emotion").reset_index(name="clips"))
    prof["share"] = prof["clips"] / len(res)
    prof["group"] = prof["emotion"].map(cfg["groups"])
    st.altair_chart(
        alt.Chart(prof).mark_bar().encode(
            x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of clips"),
            y=alt.Y("emotion:N", sort=EMO_ORDER, title=None),
            color=alt.Color("emotion:N", scale=color_scale(EMO_ORDER), legend=None),
            tooltip=["emotion", "group", "clips", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=320),
        width="stretch",
    )

# ------------------------------------------------------------------ 2. 5-minute trends
with tab_trend:
    view = st.radio("Show", ["4 emotion groups", "12 emotions"], index=0, horizontal=True)
    col, cats = ("group", GROUPS) if view == "4 emotion groups" else ("emotion", EMO_ORDER)
    long, n_bin = bin_counts(res, col, cats)

    st.markdown(
        f"**How to read this chart:** the episode is cut into **{BIN_MIN}-minute parts**. Each bar is one part, "
        "and its colours show **what percentage of the clips in that part** had each emotion, so every bar "
        "adds up to 100%. The number above a bar is how many clips that part has.")
    first = long[(long["bin"] == n_bin.index[0])].sort_values("count", ascending=False).iloc[0]
    if first["n"] > 0:
        st.caption(f"Example: in minutes {first['minutes']} there are {int(first['n'])} clips; "
                   f"{int(first['count'])} of them are {first['emotion']}, so that colour fills "
                   f"{first['share']:.0%} of the bar.")

    bars = alt.Chart(long).mark_bar().encode(
        x=alt.X("minutes:N", sort=list(dict.fromkeys(long.sort_values("bin")["minutes"])),
                title="minutes into the episode", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("count:Q", stack="normalize", axis=alt.Axis(format="%"), title="share of clips in this part"),
        color=alt.Color("emotion:N", scale=color_scale(cats), sort=cats, title=None),
        order=alt.Order("order:Q", sort="ascending"),
        tooltip=[alt.Tooltip("minutes:N", title="minutes"), "emotion",
                 alt.Tooltip("count:Q", title="clips"), alt.Tooltip("n:Q", title="clips in this part"),
                 alt.Tooltip("share:Q", format=".0%")],
    )
    nlab = (pd.DataFrame({"bin": n_bin.index, "n": n_bin.values})
            .assign(minutes=lambda d: d["bin"].map(lambda b: f"{b * BIN_MIN}–{(b + 1) * BIN_MIN}"),
                    label=lambda d: "n=" + d["n"].astype(str)))
    text = alt.Chart(nlab).mark_text(dy=-8, fontSize=11).encode(
        x=alt.X("minutes:N", sort=list(nlab["minutes"])), y=alt.datum(1.0), text="label:N")
    st.altair_chart((bars + text).properties(height=380), width="stretch")

    # highlight the most and least emotional parts (parts with enough clips only)
    emo_share = (res.assign(bin=(res["minute"] // BIN_MIN).astype(int))
                 .groupby("bin")["emotion"].apply(lambda e: (e != "neutral").mean()))
    ok = emo_share[n_bin.reindex(emo_share.index).fillna(0) >= MIN_CLIPS_BIN]
    if len(ok):
        hi, lo = ok.idxmax(), ok.idxmin()
        st.info(f"🔥 Most emotional part: **minutes {hi * BIN_MIN}–{(hi + 1) * BIN_MIN}** "
                f"({ok[hi]:.0%} of its clips are not neutral).  \n"
                f"😐 Calmest part: **minutes {lo * BIN_MIN}–{(lo + 1) * BIN_MIN}** ({ok[lo]:.0%} not neutral).")
    small = [f"{b * BIN_MIN}–{(b + 1) * BIN_MIN}" for b, v in n_bin.items() if 0 < v < MIN_CLIPS_BIN]
    if small:
        st.caption(f"⚠️ Parts with fewer than {MIN_CLIPS_BIN} clips ({', '.join(small)} min) are too small "
                   "to trust: one clip changes their share a lot.")

    with st.expander("Table: share of each emotion per 5-minute part"):
        tab = long.pivot(index="minutes", columns="emotion", values="share").reindex(columns=cats)
        tab = tab.loc[list(dict.fromkeys(long.sort_values("bin")["minutes"]))]
        tab.insert(0, "clips", n_bin.values)
        st.dataframe(tab.style.format({c: "{:.0%}" for c in cats}), width="stretch")

# ------------------------------------------------------------------ 3. Timeline
with tab_time:
    st.markdown("Every dot is one clip: its position shows **when** it was said and **which emotion** the "
                "model predicted. Hover over a dot to read the Urdu text.")
    st.altair_chart(
        alt.Chart(res).mark_circle(size=70, opacity=0.8).encode(
            x=alt.X("minute:Q", title="minute"),
            y=alt.Y("emotion:N", sort=EMO_ORDER, title=None),
            color=alt.Color("group:N", scale=color_scale(GROUPS), title="group"),
            tooltip=["minute", "emotion", "confidence", "transcript"],
        ).properties(height=400),
        width="stretch",
    )

# ------------------------------------------------------------------ 4. Genre
with tab_genre:
    if genre is None:
        st.info("No genre model found in the model folder.")
    else:
        avg, votes = genre["avg"], genre["votes"]
        st.subheader(f"🏷️ Predicted genre: {avg.index[0]} ({avg.iat[0]:.0%})")
        g1, g2 = st.columns(2)
        g1.metric("Method 1: average probability", avg.index[0], f"{avg.iat[0]:.0%} average probability",
                  delta_color="off")
        g2.metric("Method 2: majority vote", votes.index[0], f"{votes.iat[0]} of {len(res)} clips",
                  delta_color="off")
        if avg.index[0] == votes.index[0]:
            st.success("Both methods agree, so the prediction is more trustworthy.")
        else:
            st.warning("The two methods disagree: the episode probably mixes topics, so treat the genre "
                       "with care.")
        st.markdown("**How the genre is found:** the model first predicts a genre for every clip. "
                    "*Average probability* averages the 12 genre probabilities over all clips and takes the "
                    "highest. *Majority vote* lets every clip vote for its most likely genre.")
        both = pd.concat([
            avg.rename("value").rename_axis("genre").reset_index().assign(method="average probability"),
            (votes / votes.sum()).rename("value").rename_axis("genre").reset_index().assign(method="share of clip votes"),
        ])
        st.altair_chart(
            alt.Chart(both).mark_bar().encode(
                x=alt.X("value:Q", axis=alt.Axis(format="%"), title=None),
                y=alt.Y("genre:N", sort=list(avg.index), title=None),
                yOffset="method:N",
                color=alt.Color("method:N", scale=alt.Scale(range=["#4c72b0", "#dd8452"]), title=None),
                tooltip=["genre", "method", alt.Tooltip("value:Q", format=".1%")],
            ).properties(height=420),
            width="stretch",
        )
        st.caption("On held-out test episodes this model gets the genre right for 41 of 59 episodes (about 70%). Economy talk shows "
                   "are often confused between Politics and Business, and Education and IT are the hardest.")

# ------------------------------------------------------------------ 5. All clips
with tab_clips:
    pick = st.multiselect("Show only these emotions", EMO_ORDER, default=[],
                          placeholder="all emotions")
    view_df = res if not pick else res[res["emotion"].isin(pick)]
    st.caption(f"{len(view_df)} of {len(res)} clips shown.")
    st.dataframe(view_df[["minute", "start_s", "emotion", "group", "confidence", "transcript"]],
                 width="stretch", height=420)
    st.download_button("⬇️ Download predictions for all clips (CSV)",
                       res.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"emotions_{Path(file.name).stem}.csv", mime="text/csv")
