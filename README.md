# Trend Detector

Finding the dominant topics in AI/tech Reddit posts and detecting when a topic suddenly rises, using two topic models (TF-IDF + NMF and BERTopic) and a rolling z-score.

## Question

Which AI/tech topics rose and fell in 2025, and do the spikes line up with real launches and news?

Events used to validate detected trends:
- DeepSeek R1 release (late January 2025)
- US "Liberation Day" tariffs (April 2, 2025)
- GPT-5 launch (August 7, 2025)
- Claude 4 models launch (May 22, 2025)

**Short answer:** yes. With BERTopic topics, the detector flags all 4 events in the week they happened (GPT-5: z = 41.7; DeepSeek R1: z = 15.6; Claude 4: z = 12.1; tariffs: z = 4.3, one week late), plus about a dozen other real launches and news stories it was never told about (Sora 2, GPT-4o image generation, Deep Research, Claude 3.7 Sonnet, o3, the TikTok ban, Grok 3, ...).

## Data

- **Source:** Arctic Shift download tool (arctic-shift.photon-reddit.com/download-tool), posts only (no comments), downloaded 2026-11-21.
- **Subreddits:** r/OpenAI (57,180 posts), r/ClaudeAI (43,219), r/technology (51,539), r/artificial (19,818). Total: 171,756. (r/ClaudeAI was added on 2026-11-21, same settings.)
- **Requested window:** 2024-11-01 → 2025-12-31.
- **Actual window:** 2024-11-01 → 2025-12-30 in all four files (earliest post 00:03 UTC, latest 23:57 UTC). The tool's end date is exclusive, so Dec 31, 2025 is missing.
- Nov–Dec 2024 is used only as warm-up history for the rolling baseline, not reported as trends.
- Raw files live in `data/raw/` (git-ignored, never edited).

## Cleaning decisions

All steps are in `src/cleaning.py` and run in `notebooks/01_eda.ipynb`.

1. **Incomplete weeks are dropped** at both ends before any weekly analysis. The first week (starting Fri 2024-11-01) has only 3 days, and the last (containing the missing Dec 31) is partial. Partial weeks would show artificially low counts and look like a false drop in activity. This also makes the missing Dec 31 irrelevant. Kept: Mon 2024-11-04 → Sun 2025-12-28.
2. **Removed posts:** keep posts that were never removed (`removed_by_category` is NaN) **and posts removed by a moderator**. Reading samples showed moderator-removed posts are mostly normal on-topic posts that broke a subreddit rule. Posts filtered by automod (spam, new accounts), by Reddit's site-wide filters, deleted by the author, or taken down are dropped.
3. **`text` = title + body.** The body counts as empty when it is `""` (link post), `[removed]`, `[deleted]` or only a URL; URLs are removed from the body. Reddit replaced the *title* of ~800 moderator-removed posts (almost all in r/ClaudeAI) with `[ Removed by moderator ]`; such a title counts as empty too.
4. **Duplicates:** same author + same title = one post, even across subreddits. A link cross-posted to two subreddits is one story, not two, and shouldn't count twice in weekly topic shares. The earliest copy is kept.
5. **Very short posts:** fewer than 3 words are dropped ("😭", "Hello", "Who agrees?"). 3-word titles such as "Memory for Claude" already name a topic.
6. **Non-English:** there is no language field, so posts where less than 50% of letters are Latin (A–Z) are dropped. This removes Chinese, Russian etc., but not Spanish or Portuguese (see Limitations).
7. **Bots:** `AutoModerator` and accounts whose name ends in "bot" (not "robot"). Heavy human "news curators" (the top 10 authors write 11% of posts) are kept.

| Step | Posts left | Dropped |
|---|---:|---:|
| raw posts | 171,756 | 0 |
| keep never-removed + moderator-removed | 100,518 | 71,238 |
| drop partial first/last week | 99,581 | 937 |
| drop duplicates (author + title) | 96,152 | 3,429 |
| drop posts with < 3 words | 93,433 | 2,719 |
| drop mostly non-Latin posts | 93,269 | 164 |
| drop bots | **93,230** | 39 |

**Exploratory findings** (`figures/eda_*.png`):
- Volumes differ a lot between subreddits and over time (r/ClaudeAI falls from ~250 to ~50–100 posts/week after August, which looks like a moderation change), so every topic count is normalized by the week's total.
- The biggest volume spikes are launches: r/OpenAI in the GPT-5 week (1,947 posts, ~4× normal) and the Sora 2 week; r/ClaudeAI in the Claude 3.7 Sonnet week.
- r/technology is headline-only links (median 12 words); r/ClaudeAI has long self-posts (median 55 words).
- r/technology and r/OpenAI are three quarters of the clean data.

## Method

### Text → words (shared by both models)
Both models and the evaluation use the same text preparation (`src/topics.py`): punctuation removed exactly as BERTopic does it ("GPT-5" → "GPT5"), English stop words plus Reddit filler words and contractions, and words must appear in at least 10 posts and at most 50% of posts. This way both models' top words come from the same 15,000-word vocabulary and can be compared.

### Baseline: TF-IDF + NMF (`notebooks/02_baseline.ipynb`)
- **TF-IDF** turns each post into a vector of word weights: frequent in this post × rare overall.
- **NMF** factorizes the posts × words matrix into posts × topics (W) and topics × words (H), all non-negative, so each post is an additive mix of topics, and each topic is a weighted list of words.
- k (number of topics) was chosen by coherence over k ∈ {10, 15, 20, 25, 30, 40} → **k = 30**. Each post gets its highest-weight topic.

### BERTopic (`notebooks/03_bertopic.ipynb`, embeddings by `src/embed.py`)
1. **Embeddings:** each post → 384 numbers with `all-MiniLM-L6-v2`. Posts with similar meaning get vectors pointing in similar directions. Computed once and cached.
2. **UMAP:** 384 → 5 dimensions (`n_neighbors=15`, `min_dist=0`, cosine, `random_state=42`), because density-based clustering fails in very high dimensions.
3. **HDBSCAN:** groups dense regions (`min_cluster_size=150`, `min_samples=5`), finds the number of topics itself, and labels posts in no dense region as **outliers (−1)**.
4. **c-TF-IDF:** TF-IDF where each cluster is one document → the words that characterize each cluster. The vocabulary is fixed in advance (pitfall: BERTopic counts words per *cluster*, so `max_df=0.5` would otherwise remove words like "claude").

### Trend detection (`src/trends.py`, `notebooks/04_trends.ipynb`)
- **Weekly share** of each topic = its posts that week ÷ all posts that week.
- **Baseline** = mean and standard deviation of the share over the **previous 8 weeks** (current week excluded; std floored at 0.2 percentage points).
- **z-score** = (share − baseline mean) ÷ baseline std.
- **Emerging** = z ≥ 2.5 and ≥ 30 posts that week. Consecutive flagged weeks are merged into one episode. Flags are reported from the week of 2024-12-30.
- Events are checked with ±1 week tolerance.

## Evaluation (`notebooks/05_evaluation.ipynb`)

| | NMF (k = 30) | BERTopic (all) | BERTopic (30 biggest) |
|---|---:|---:|---:|
| topics | 30 | 95 | 30 |
| NPMI coherence (mean over topics) | **0.233** | 0.081 | 0.125 |
| NPMI (weighted by posts) | **0.225** | 0.117 | 0.140 |
| topic diversity | 0.713 | 0.874 | **0.963** |
| posts with no topic | 0.3% | 39.1% | — |
| largest topic (share of posts) | 13.3% | 2.8% | — |
| planned events detected (04_trends) | 2 / 4 | **4 / 4** | — |
| human check: share "fits" (100 posts) | *pending* | *pending* | — |

- **NPMI** (`src/topics.py`): for every pair of a topic's top-10 words, how much more often they appear in the same post than chance, normalized to [−1, 1]; averaged over pairs.
- **Diversity:** share of unique words among all topics' top-10 words.
- **Human check:** 100 random posts (`evaluation/labeling_sample.csv`), each model's topic judged 0 / 1 / 2.

Reading the table: NMF wins on coherence, but partly because NPMI measures exactly what NMF optimizes (word co-occurrence), and because coherence can't tell a *generic* topic from a *coherent* one (NMF's 11% "time / prompt / people" topic scores well). BERTopic names clusters by their most distinctive, rarer words, which lowers NPMI but gives specific, non-overlapping topics. For the actual goal, spotting events, BERTopic is clearly better.

## Findings

1. **All 4 planned events were detected with BERTopic**, in the event's week:

   | Event | BERTopic topic | Week flagged | Peak z | NMF |
   |---|---|---|---:|---|
   | DeepSeek R1 | `deepseek_r1_deepseeks` | Jan 20 + Jan 27 | 15.6 | detected (17.4) |
   | US tariffs | `tariffs_tariff_trumps` | Apr 7 (one week late: only 27 posts the week before) | 4.3 | missed: tariffs buried in a broad politics/Apple/chips topic |
   | Claude 4 | `opus_sonnet_jsx` | May 19 | 12.1 | missed: Claude posts in broad Claude topics |
   | GPT-5 | `gpt5_gpt_gpt4o` | Aug 4 | 41.7 | detected (33.7) |

2. **The strongest spikes of the year were launches nobody listed:** Sora 2 (z = 87, the invite-code frenzy is its own topic), GPT-4o image generation (z = 27.5), Deep Research (22), Claude 3.7 Sonnet (19.7), o3 / o4-mini (17.5), the TikTok ban (15.9). Political tech news also shows up: DOGE and Treasury, Meta ending fact-checking, Musk's bid for OpenAI, Grok 3 and the Grok "MechaHitler" incident.
3. **Topic granularity matters more than the detector.** The same z-score rule caught 2/4 events with NMF's broad topics and 4/4 with BERTopic's specific ones: a small event's spike disappears inside a broad topic.
4. **Product launches dominate the trend landscape** in these subreddits. Policy events (tariffs) produce smaller, slower spikes, mostly in r/technology.

## Limitations

- **Moderation shapes the data.** 55% of all posts had been removed (by moderators, automod or Reddit's filters) before I cleaned anything; r/ClaudeAI's volume drops sharply after August, likely a rule change. Trends partly reflect what moderators allowed.
- **A few heavy posters:** the top 10 authors write 11% of posts (mostly news links in r/technology and r/OpenAI), so r/technology's topics partly reflect what a few people chose to share.
- **Language filter is crude:** Spanish/Portuguese/Polish posts remain (BERTopic even made a Spanish topic).
- **Spam campaigns look like trends** (e.g. "Free Raspberry Pi 5 from Auvik" in r/technology).
- **39% BERTopic outliers:** these posts never contribute to any trend.
- **The detector is tuned by eye:** z ≥ 2.5 gives 60 episodes; z ≥ 6 gives 28. There is no labeled set of "true trends", so I can only check recall on 4 known events, not precision.
- **Coherence is an imperfect metric** (see Evaluation); the human check covers only 100 posts, labeled by one person.
- **Reproducibility:** UMAP and HDBSCAN results depend on `random_state=42` and may still differ slightly across machines or library versions.

## What I'd do next

- Add comments (not just posts) for much more text per week.
- Use BERTopic's `topics_over_time` or a change-point method instead of a fixed z threshold, and tune it on a list of known events.
- A multilingual embedding model to include r/Romania-style non-English data.
- Compare UMAP with PCA (PCA is deterministic) and see how much the topics change.
- Detect spam campaigns (many new accounts posting near-identical text) as a cleaning step.

## How to run

```bash
source .venv/bin/activate
pip install -r requirements.txt
python src/embed.py               # once, ~5 min on Apple Silicon (downloads the model)
# then run the notebooks in order:
# 01_eda → 02_baseline → 03_bertopic → 04_trends → 05_evaluation
```

## Repo layout

```
data/raw/           original Arctic Shift dumps (git-ignored)
data/processed/     clean posts, embeddings, topic assignments (git-ignored)
notebooks/          01_eda, 02_baseline, 03_bertopic, 04_trends, 05_evaluation
src/                cleaning.py, embed.py, topics.py, trends.py
figures/            all plots (.png) and interactive BERTopic charts (.html)
evaluation/         hand-labeling sample and comparison table
web/                static dashboard (index.html, style.css, app.js, data.js)
```

## Web dashboard

A small static page to explore the results in the browser: pick a topic model and a sensitivity level, see which real events were caught, the biggest spikes of the year, and each topic's weekly share and z-score with example posts. The z-scores are recomputed in the browser with the same rules as `src/trends.py`.

```bash
python export_web_data.py    # once, after the notebooks: writes web/data.js
open web/index.html          # or double-click it; no server or internet needed
```

The web dashboard (`web/`) was built with the help of AI.
