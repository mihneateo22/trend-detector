"""Cleaning steps for the Reddit trend detector.

Every function takes a DataFrame and returns a NEW DataFrame (the input is
never changed). The notebook 01_eda.ipynb calls them one by one and records
how many posts each step drops (the "cleaning funnel").
"""

import pandas as pd

# Posts in these removal categories are kept. NaN (never removed) is handled
# separately because `isin` never matches NaN.
KEEP_REMOVED_CATEGORIES = ["moderator"]

# Weeks start on Monday. 2024-11-01 is a Friday and 2025-12-30 a Tuesday, so the
# first and last weeks are partial. Keep from the first Monday up to (not
# including) the Monday after the last full week.
FIRST_FULL_WEEK = pd.Timestamp("2024-11-04", tz="UTC")
END_EXCLUSIVE = pd.Timestamp("2025-12-29", tz="UTC")

MIN_WORDS = 3

# AutoModerator plus accounts whose name ends in "bot" (but not "robot").
BOT_PATTERN = r"(?i)^automoderator$|(?<!ro)bot\d*$"

# Minimum share of Latin letters among all letters for a post to count as
# (probably) English. Arctic Shift has no language field for these posts.
MIN_LATIN_SHARE = 0.5

URL_PATTERN = r"https?://\S+"

# Reddit replaces the TITLE of some removed posts with a placeholder
# (~800 posts, almost all moderator-removed posts in r/ClaudeAI).
PLACEHOLDER_TITLE = r"(?i)^\[\s*removed by (?:moderator|reddit)\s*\]$"


def keep_removal_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Keep posts that were never removed (NaN) or removed by a moderator."""
    keep = df["removed_by_category"].isna() | df["removed_by_category"].isin(KEEP_REMOVED_CATEGORIES)
    return df[keep].copy()


def add_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """text = title + newline + body, with useless bodies treated as empty.

    A body counts as empty when it is "", "[removed]", "[deleted]" or only a URL.
    URLs inside the body are removed (they are noise for a topic model).
    A placeholder title like "[ Removed by moderator ]" counts as empty too, so
    those posts end up with 0 words and are dropped by `drop_short`.
    """
    out = df.copy()
    body = out["selftext"].fillna("")
    body = body.mask(body.isin(["[removed]", "[deleted]"]), "")
    body = body.str.replace(URL_PATTERN, " ", regex=True).str.strip()
    title = out["title"].fillna("").str.strip()
    title = title.mask(title.str.contains(PLACEHOLDER_TITLE, regex=True), "")
    out["text"] = (title + "\n" + body).str.strip()
    out["n_words"] = out["text"].str.split().str.len()
    return out


def keep_full_weeks(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the partial first and last weeks."""
    in_range = (df["created_utc"] >= FIRST_FULL_WEEK) & (df["created_utc"] < END_EXCLUSIVE)
    return df[in_range].copy()


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Same author + same title counts as one post, even in another subreddit.

    Cross-posts of one link to several subreddits would otherwise count the
    same story two or three times in the weekly topic shares. Keep the earliest.
    """
    return df.sort_values("created_utc").drop_duplicates(subset=["author", "title"], keep="first").copy()


def drop_short(df: pd.DataFrame) -> pd.DataFrame:
    """Drop posts whose text has fewer than MIN_WORDS words."""
    return df[df["n_words"] >= MIN_WORDS].copy()


def drop_non_latin(df: pd.DataFrame) -> pd.DataFrame:
    """Drop posts written mostly in non-Latin scripts (Chinese, Russian, ...)."""
    letters = df["text"].str.count(r"[^\W\d_]")
    latin = df["text"].str.count(r"[A-Za-z]")
    latin_share = latin / letters.where(letters > 0)
    return df[latin_share >= MIN_LATIN_SHARE].copy()


def drop_bots(df: pd.DataFrame) -> pd.DataFrame:
    """Drop AutoModerator and accounts whose name ends in 'bot'."""
    is_bot = df["author"].fillna("").str.contains(BOT_PATTERN, regex=True)
    return df[~is_bot].copy()


# The order the notebook applies the steps in, with a readable name for each.
STEPS = [
    ("keep never-removed + moderator-removed", keep_removal_categories),
    ("build text column", add_text_column),
    ("drop partial first/last week", keep_full_weeks),
    ("drop duplicates (author + title)", drop_duplicates),
    (f"drop posts with < {MIN_WORDS} words", drop_short),
    ("drop mostly non-Latin posts", drop_non_latin),
    ("drop bots", drop_bots),
]


def run_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all STEPS in order. Returns (clean_df, funnel_table)."""
    rows = [{"step": "raw posts", "posts_left": len(df), "dropped": 0}]
    for name, step in STEPS:
        before = len(df)
        df = step(df)
        rows.append({"step": name, "posts_left": len(df), "dropped": before - len(df)})
    return df, pd.DataFrame(rows)
