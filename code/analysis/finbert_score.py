"""Item 2a: score every kept tweet in the text universe with FinBERT (traditional-ML arm).

ProsusAI/finbert (a BERT model fine-tuned on financial news for positive / negative / neutral).
Writes results/finbert_scores.csv: one row per tweet with P(positive), P(negative), P(neutral).
Runs on Apple-silicon GPU (MPS) when available, else CPU.

    HF_HOME=<cache dir> python finbert_score.py
"""
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from panel import DATA, MIN_TWEETS

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)
MODEL = "ProsusAI/finbert"

t = pd.read_csv(DATA / "tweets_clean.csv", usecols=["ticker", "trading_day", "created_at", "text_model", "keep"])
sd = pd.read_csv(DATA / "stock_day.csv")
t = t[t.keep].merge(sd.loc[sd.n_keep >= MIN_TWEETS, ["ticker", "trading_day"]]).reset_index(drop=True)
print(len(t), "tweets", flush=True)

dev = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(dev).eval()
labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]

probs = []
texts = t.text_model.fillna("").tolist()
with torch.no_grad():
    for i in range(0, len(texts), 128):
        enc = tok(texts[i:i + 128], padding=True, truncation=True, max_length=96, return_tensors="pt").to(dev)
        probs.append(torch.softmax(model(**enc).logits, -1).float().cpu())
        if i % 12800 == 0:
            print(f"  {i}/{len(texts)}", flush=True)
P = torch.cat(probs).numpy()
for j, lab in enumerate(labels):
    t[f"p_{lab}"] = P[:, j]
t.drop(columns=["text_model", "keep"]).to_csv(OUT / "finbert_scores.csv", index=False)
print("labels", labels, "| mean", t[[f"p_{l}" for l in labels]].mean().round(3).to_dict())
