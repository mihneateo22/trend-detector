"""Shared settings and evaluation helpers for both topic models.

Both models (TF-IDF + NMF and BERTopic) use the SAME tokenizer settings, so
their top words come from the same vocabulary and the coherence scores are
comparable.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

# Words that are frequent in Reddit posts but say nothing about the topic.
EXTRA_STOP_WORDS = {
    "https", "http", "www", "com", "amp", "just", "like", "don", "ve", "ll", "im",
    "isn", "doesn", "didn", "does", "really", "know", "think", "use", "using", "used",
    "new", "want", "got", "get", "make", "way", "thing", "things", "going", "need",
    "say", "said", "post", "reddit", "anyone", "help", "question",
    # contractions after punctuation is removed ("don't" -> "dont")
    "dont", "ive", "doesnt", "didnt", "isnt", "cant", "wont", "thats", "youre", "theyre",
    "whats", "id", "youve", "ill", "wasnt", "arent", "havent", "shouldnt", "wouldnt",
    "couldnt", "theres", "lets", "hes", "shes", "weve", "theyve", "youll", "itll",
}
STOP_WORDS = sorted(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS)

# A token = a letter followed by at least one letter or digit ("gpt", "o3", "r1"; "4o" is dropped).
TOKEN_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b"

MIN_DF = 10      # a word must appear in at least 10 posts
MAX_DF = 0.5     # ...and in at most half of all posts
N_TOP_WORDS = 10


def words_text(texts):
    """The text exactly as BERTopic sees it before counting words.

    BERTopic (for English) replaces newlines/tabs with spaces and deletes every
    character that is not a letter, digit or space: "GPT-5" -> "GPT5",
    "don't" -> "dont". NMF and the coherence check use this same version, so
    all three count exactly the same words.
    """
    texts = pd.Series(texts)   # also accepts a plain list
    return (texts.str.replace(r"[\n\t]", " ", regex=True)
                 .str.replace(r"[^A-Za-z0-9 ]+", "", regex=True))


def make_count_vectorizer() -> CountVectorizer:
    """The tokenizer settings shared by both models."""
    return CountVectorizer(stop_words=STOP_WORDS, token_pattern=TOKEN_PATTERN,
                           min_df=MIN_DF, max_df=MAX_DF)


def make_bertopic_vectorizer(texts) -> CountVectorizer:
    """Tokenizer for BERTopic's c-TF-IDF step, with the vocabulary fixed in advance.

    Pitfall: BERTopic glues all posts of a cluster into ONE document before
    counting words. With ~100 clusters, min_df/max_df would then mean "in at
    least 10 *clusters*" / "in at most half of the *clusters*", which throws out
    words like "claude" or "chatgpt". So the vocabulary is computed on the posts
    (exactly like for NMF) and then passed in fixed.
    """
    vocabulary = make_count_vectorizer().fit(words_text(texts)).vocabulary_
    return CountVectorizer(stop_words=STOP_WORDS, token_pattern=TOKEN_PATTERN,
                           vocabulary=sorted(vocabulary))


def reference_matrix(texts):
    """posts × words True/False matrix: does word w appear in post d? (on words_text)

    This is what coherence is measured against. Returns (matrix, {word: column}).
    """
    vec = make_count_vectorizer()
    vec.set_params(binary=True)          # count 1 per post, not the number of repeats
    present = vec.fit_transform(words_text(texts)).tocsc()   # column slicing is fast in CSC format
    return present, vec.vocabulary_


def npmi_topic(words, present, column_of) -> float:
    """NPMI coherence of one topic: average over all pairs of its top words.

    For two words a and b, with N posts:
        p(a) = share of posts containing a,  p(a,b) = share containing both
        PMI  = log( p(a,b) / (p(a) * p(b)) )      > 0 if they co-occur more than chance
        NPMI = PMI / -log(p(a,b))                 squeezed into [-1, 1]
    A pair that never co-occurs gets -1.
    """
    cols = [column_of[w] for w in words if w in column_of]
    if len(cols) < 2:
        return np.nan
    n_posts = present.shape[0]
    sub = present[:, cols].astype(np.float64)
    both = (sub.T @ sub).toarray() / n_posts       # both[i, j] = p(word i and word j)
    single = np.diag(both)                         # p(word i)
    scores = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            p_ab = both[i, j]
            if p_ab == 0:
                scores.append(-1.0)
            else:
                pmi = np.log(p_ab / (single[i] * single[j]))
                scores.append(pmi / -np.log(p_ab))
    return float(np.mean(scores))


def npmi_coherence(topic_words, present, column_of):
    """NPMI of each topic and the mean over topics. Returns (mean, list per topic)."""
    per_topic = [npmi_topic(words[:N_TOP_WORDS], present, column_of) for words in topic_words]
    return float(np.nanmean(per_topic)), per_topic


def topic_diversity(topic_words) -> float:
    """Share of unique words among all topics' top words (1 = no word repeated)."""
    words = [w for t in topic_words for w in t[:N_TOP_WORDS]]
    return len(set(words)) / len(words)
