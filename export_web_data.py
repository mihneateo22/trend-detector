"""Export the results to web/data.js for the static HTML dashboard.

Run once from the project root (venv active):
    python export_web_data.py
Then open web/index.html in the browser (double-click).

Only weekly COUNTS are exported. The share, rolling z-score and flagging are
recomputed in the browser (web/app.js), with the same rules as src/trends.py.
"""

import json
from pathlib import Path

import pandas as pd

from src import trends

ROOT = Path(__file__).parent
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "web" / "data.js"
TITLES_PER_WEEK = 3

posts = pd.read_parquet(PROCESSED / "posts_clean.parquet")
posts = (posts.merge(pd.read_parquet(PROCESSED / "bertopic_doc_topics.parquet")[["id", "bt_topic"]], on="id")
              .merge(pd.read_parquet(PROCESSED / "nmf_doc_topics.parquet")[["id", "nmf_topic"]], on="id"))

data = {"report_start": str(trends.REPORT_START.date()), "models": {}}

for model, col, words_file in [("BERTopic", "bt_topic", "bertopic_topic_words.csv"),
                               ("NMF", "nmf_topic", "nmf_topic_words.csv")]:
    docs = posts[["week", col]].rename(columns={col: "topic"})
    counts = trends.weekly_counts(docs)            # weeks × topics, empty weeks = 0
    totals = counts.sum(axis=1)                    # includes outliers (-1)
    words = pd.read_csv(PROCESSED / words_file).set_index("topic")
    topic_ids = [t for t in counts.columns if t != -1]

    # a few example titles per topic and week (longest posts first)
    examples = {}
    sub = posts[posts[col] != -1].sort_values("n_words", ascending=False)
    for (t, w), grp in sub.groupby([col, "week"]):
        top = grp.head(TITLES_PER_WEEK)
        examples.setdefault(str(t), {})[str(w.date())] = [
            [s, title[:160], pid] for s, title, pid in zip(top["subreddit"], top["title"], top["id"])]

    data["weeks"] = [str(w.date()) for w in counts.index]
    data["models"][model] = {
        "totals": totals.astype(int).tolist(),
        "topics": [{"id": int(t), "label": words.loc[t, "label"], "words": words.loc[t, "top_words"],
                    "counts": counts[t].astype(int).tolist()} for t in topic_ids],
        "examples": examples,
    }

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("window.DATA = " + json.dumps(data) + ";\n", encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")
