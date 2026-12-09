"""Trend detection on top of any topic model.

Input: one row per post with a `week` (Monday the week starts on) and a
`topic` (an int; -1 = outlier / no topic).

Definition used in this project:
    share(t, w)   = posts of topic t in week w / ALL posts in week w
    baseline      = mean and std of share(t, ·) over the PREVIOUS `window` weeks
    z(t, w)       = (share(t, w) - baseline mean) / max(baseline std, min_std)
    emerging      = z >= z_threshold  AND  at least `min_posts` posts that week
"""

import pandas as pd

WINDOW = 8            # weeks of history in the rolling baseline
MIN_PERIODS = 6       # need at least 6 past weeks before computing a z-score
MIN_STD = 0.002       # std floor (0.2 percentage points): stops tiny topics from exploding
Z_THRESHOLD = 2.5
MIN_POSTS = 30
REPORT_START = pd.Timestamp("2024-12-30")  # Nov–Dec 2024 is warm-up history only


def weekly_counts(docs: pd.DataFrame, topic_col: str = "topic") -> pd.DataFrame:
    """weeks × topics table of post counts, with every week present (empty weeks = 0)."""
    counts = docs.groupby(["week", topic_col]).size().unstack(topic_col, fill_value=0)
    all_weeks = pd.date_range(docs["week"].min(), docs["week"].max(), freq="7D")
    return counts.reindex(all_weeks, fill_value=0).rename_axis("week")


def weekly_share(counts: pd.DataFrame) -> pd.DataFrame:
    """Divide each week's counts by that week's total posts (including outliers)."""
    totals = counts.sum(axis=1)
    return counts.div(totals, axis=0)


def zscores(share: pd.DataFrame, window: int = WINDOW, min_periods: int = MIN_PERIODS,
            min_std: float = MIN_STD) -> pd.DataFrame:
    """z-score of each week against the previous `window` weeks (current week excluded)."""
    past = share.shift(1).rolling(window, min_periods=min_periods)
    mean = past.mean()
    std = past.std().clip(lower=min_std)
    return (share - mean) / std


def flag_emerging(z: pd.DataFrame, counts: pd.DataFrame, z_threshold: float = Z_THRESHOLD,
                  min_posts: int = MIN_POSTS, report_start: pd.Timestamp = REPORT_START) -> pd.DataFrame:
    """Long table: one row per (week, topic) that is flagged as emerging."""
    flags = (z >= z_threshold) & (counts >= min_posts)
    flags = flags[flags.index >= report_start]
    long = flags.stack()
    long = long[long].index.to_frame(index=False)
    long.columns = ["week", "topic"]
    long["z"] = [z.at[w, t] for w, t in zip(long["week"], long["topic"])]
    long["posts"] = [counts.at[w, t] for w, t in zip(long["week"], long["topic"])]
    return long.sort_values(["week", "z"], ascending=[True, False]).reset_index(drop=True)


def episodes(flagged: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive flagged weeks of the same topic into one episode."""
    rows = []
    for topic, grp in flagged.sort_values("week").groupby("topic"):
        # a new episode starts when the gap to the previous flagged week is > 7 days
        new_episode = grp["week"].diff().dt.days.fillna(999) > 7
        for _, ep in grp.groupby(new_episode.cumsum()):
            peak = ep.loc[ep["z"].idxmax()]
            rows.append({"topic": topic, "start": ep["week"].min(), "weeks": len(ep),
                         "peak_week": peak["week"], "peak_z": round(peak["z"], 1),
                         "posts_at_peak": int(peak["posts"])})
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


def week_of(date: str) -> pd.Timestamp:
    """The Monday that starts the week containing `date`."""
    d = pd.Timestamp(date)
    return d - pd.Timedelta(days=d.weekday())


def expected_topic_response(z: pd.DataFrame, counts: pd.DataFrame, events: dict[str, tuple[str, str]],
                            topic_words: dict, tolerance_weeks: int = 1,
                            z_threshold: float = Z_THRESHOLD) -> pd.DataFrame:
    """For each event, find the topic(s) whose top words contain the event's keyword
    and report their highest z-score within ± tolerance weeks of the event.

    events: {name: (date, keyword)}; topic_words: {topic: "space separated top words"}
    """
    rows = []
    for name, (date, keyword) in events.items():
        wk = week_of(date)
        window = z.index[(z.index >= wk - pd.Timedelta(weeks=tolerance_weeks)) &
                         (z.index <= wk + pd.Timedelta(weeks=tolerance_weeks))]
        matching = [t for t, words in topic_words.items() if keyword in words.split()]
        if not matching:
            rows.append({"event": name, "keyword": keyword, "topic": "no topic has this word",
                         "max_z_near_event": None, "week_of_max": None, "posts": None, "flagged": False})
            continue
        for t in matching:
            zz = z.loc[window, t]
            cc = counts.loc[window, t]
            best_week = zz.idxmax()
            # flagged if ANY week in the window passes both rules (not only the max-z week)
            passes = (zz >= z_threshold) & (cc >= MIN_POSTS)
            rows.append({"event": name, "keyword": keyword, "topic": t,
                         "max_z_near_event": round(zz.max(), 1), "week_of_max": best_week.date(),
                         "posts": int(cc[best_week]),
                         "flagged": bool(passes.any()),
                         "flagged_weeks": ", ".join(str(w.date()) for w in passes[passes].index)})
    return pd.DataFrame(rows)


def check_events(flagged: pd.DataFrame, events: dict[str, str], labels: dict,
                 tolerance_weeks: int = 1) -> pd.DataFrame:
    """For each real event: which topics were flagged within ± tolerance weeks of it?"""
    rows = []
    for name, date in events.items():
        wk = week_of(date)
        near = flagged[(flagged["week"] - wk).abs() <= pd.Timedelta(weeks=tolerance_weeks)]
        near = near.sort_values("z", ascending=False).drop_duplicates("topic")
        rows.append({
            "event": name, "date": date, "event_week": wk.date(),
            "n_flagged_topics": len(near),
            "flagged_topics (z)": "; ".join(f"{labels.get(t, t)} ({z:.1f})" for t, z in zip(near["topic"], near["z"])),
        })
    return pd.DataFrame(rows)
