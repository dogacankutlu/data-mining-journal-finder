"""Bilgisayar Bilimleri yayın veritabanı üzerinde dergi önerici ve konu kümeleme.

Boru hattı:
    1. Özeti olan her makale için özetleri, yazar anahtar kelimelerini,
       WoS KeywordsPlus alanlarını ve bağlı oldukları Yayın (dergi) kaydını çek.
    2. Makale metinleri üzerinde TF-IDF temsili oluştur.
    3. Her dergi için makale TF-IDF vektörlerinin ortalamasından oluşan
       "profil" vektörleri hesapla (L2-normalize edilmiş). Böylece sorgu özeti,
       tüm dergilerle kosinüs benzerliği ile karşılaştırılabilir.
    4. Aynı kelime hazinesi üzerinde LDA uygulayarak yumuşak konu dağılımı elde et.
       Bu dağılım hem konu kümelerini hem de dergi sıralamada ikinci bir kanal sağlar.
    5. İki kanalı ayarlanabilir bir ağırlıkla birleştir.

Neden k-means değil: Ödev, k-means dışında bir yöntem gerektiriyor. LDA yumuşak,
yorumlanabilir konu üyelikleri sunar; ikincil dergi gruplandırması ise
journal/konu matrisi üzerinde Ward aglomeratif kümeleme kullanır.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize


DB_DEFAULT = Path(__file__).resolve().parent.parent / "CompSciencePub.sqlite"

# Hemen her CS özetinde geçen ve dergi ayrımına katkısı olmayan alan-spesifik gürültü kelimeleri
EXTRA_STOPWORDS = {
    "paper", "papers", "study", "studies", "result", "results", "method",
    "methods", "approach", "approaches", "propose", "proposed", "proposes",
    "show", "shown", "shows", "based", "using", "use", "used", "used",
    "model", "models", "system", "systems", "data", "algorithm", "algorithms",
    "analysis", "research", "work", "works", "also", "however", "thus",
    "elsevier", "rights", "reserved", "ltd", "wiley", "springer",
    "abstract", "introduction", "conclusion",
}
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | EXTRA_STOPWORDS


@dataclass
class Corpus:
    """Makale korpusunun bellek içi görünümü."""
    articles: pd.DataFrame   # AcademicRecordID, PublicationID, Title, AbstractText, ...
    journals: pd.DataFrame   # PublicationID, Name, n_articles


def load_corpus(db_path: Path | str = DB_DEFAULT, min_articles: int = 5) -> Corpus:
    """SQLite veritabanından çalışma korpusunu yükle.

    min_articles özetten azına sahip dergileri çıkar — güvenilir sıralanmaları
    mümkün değil ve konu modeline gürültü katarlar.
    """
    db_path = Path(db_path)
    if not db_path.exists():
        raise FileNotFoundError(db_path)

    con = sqlite3.connect(db_path)
    try:
        articles = pd.read_sql_query(
            """
            SELECT  ar.AcademicRecordID            AS record_id,
                    ar.PublicationId               AS publication_id,
                    ar.Title                       AS title,
                    aba.AbstractText               AS abstract
            FROM    AcademicRecord ar
            JOIN    AcademicRecordAbstract aba
                      ON aba.AcademicRecordId = ar.AcademicRecordID
            WHERE   ar.PublicationId IS NOT NULL
              AND   aba.AbstractText IS NOT NULL
              AND   length(trim(aba.AbstractText)) > 50
            """,
            con,
        )

        kw_author = pd.read_sql_query(
            """
            SELECT ark.AcademicRecordId AS record_id,
                   group_concat(ak.Name, ' ') AS author_kw
            FROM   AcademicRecordKeyword ark
            JOIN   AcademicKeyword ak ON ak.AcademicKeywordID = ark.AcademicKeywordId
            GROUP  BY ark.AcademicRecordId
            """,
            con,
        )
        kw_plus = pd.read_sql_query(
            """
            SELECT arkp.AcademicRecordId AS record_id,
                   group_concat(akp.Name, ' ') AS plus_kw
            FROM   AcademicRecordKeywordPlus arkp
            JOIN   AcademicKeywordPlus akp
                     ON akp.AcademicKeywordPlusID = arkp.AcademicKeywordPlusId
            GROUP  BY arkp.AcademicRecordId
            """,
            con,
        )
        publications = pd.read_sql_query(
            "SELECT PublicationID AS publication_id, Name AS journal FROM Publication",
            con,
        )
    finally:
        con.close()

    articles = (
        articles
        .merge(kw_author, on="record_id", how="left")
        .merge(kw_plus,   on="record_id", how="left")
        .merge(publications, on="publication_id", how="left")
        .fillna({"author_kw": "", "plus_kw": "", "title": ""})
    )

    counts = articles.groupby("publication_id").size().rename("n_articles")
    keep = counts[counts >= min_articles].index
    articles = articles[articles["publication_id"].isin(keep)].copy()

    journals = (
        articles
        .groupby(["publication_id", "journal"], as_index=False)
        .size()
        .rename(columns={"size": "n_articles"})
        .sort_values("n_articles", ascending=False)
        .reset_index(drop=True)
    )
    return Corpus(articles=articles.reset_index(drop=True), journals=journals)


_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']{2,}")
_COPYRIGHT_RE = re.compile(
    r"\(c\)\s*\d{4}.*$|copyright\s*\(c\).*$|©.*$|all rights reserved.*$",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Küçük harfe çevir, yayıncı kalıplarını sil, yalnızca kelime benzeri token'ları tut."""
    if not isinstance(text, str):
        return ""
    text = _COPYRIGHT_RE.sub(" ", text)
    return " ".join(tok.lower() for tok in _TOKEN_RE.findall(text))


def build_documents(articles: pd.DataFrame) -> pd.Series:
    """Her makale için başlık + özet + anahtar kelimeler birleştirilmiş tek belge oluştur.

    Başlık ve anahtar kelimeler iki kez tekrarlanır; böylece TF-IDF'de daha yüksek
    ağırlık kazanır. Anahtar kelimeler dergi sinyali olarak en güçlü kaynaktır.
    """
    title    = articles["title"].fillna("").map(clean_text)
    abstract = articles["abstract"].fillna("").map(clean_text)
    a_kw     = articles["author_kw"].fillna("").map(clean_text)
    p_kw     = articles["plus_kw"].fillna("").map(clean_text)

    # Başlık ve anahtar kelimeler iki kez ekleniyor — ampirik olarak top-5
    # doğruluğunu birkaç puan artırıyor, konu modelini bozmadan.
    return (title + " " + title + " "
            + abstract + " "
            + a_kw + " " + a_kw + " "
            + p_kw + " " + p_kw)


def fit_tfidf(documents: pd.Series,
              max_features: int = 40_000,
              min_df: int = 3,
              max_df: float = 0.6) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    vec = TfidfVectorizer(
        stop_words=list(STOPWORDS),
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        norm="l2",
    )
    matrix = vec.fit_transform(documents)
    return vec, matrix


def journal_profiles(tfidf: sparse.csr_matrix,
                     publication_ids: np.ndarray) -> tuple[np.ndarray, sparse.csr_matrix]:
    """Her dergi için ortalama TF-IDF vektörü, L2-normalize edilmiş.

    Sıralı dergi id dizisi ve (n_dergiler, n_özellik) boyutlu seyrek matris döndürür.
    """
    df = pd.DataFrame({"pid": publication_ids, "row": np.arange(tfidf.shape[0])})
    grouped = df.groupby("pid")["row"].apply(np.array)
    pids = grouped.index.to_numpy()

    rows = []
    for pid in pids:
        members = tfidf[grouped.loc[pid]]
        rows.append(np.asarray(members.mean(axis=0)))
    profile = sparse.csr_matrix(np.vstack(rows))
    profile = normalize(profile, norm="l2", axis=1)
    return pids, profile


def fit_topic_model(tfidf: sparse.csr_matrix,
                    n_topics: int = 25,
                    random_state: int = 7) -> LatentDirichletAllocation:
    lda = LatentDirichletAllocation(
        n_components=n_topics,
        learning_method="online",
        learning_offset=50.0,
        max_iter=20,
        random_state=random_state,
        n_jobs=-1,
    )
    lda.fit(tfidf)
    return lda


def topic_terms(lda: LatentDirichletAllocation,
                vectorizer: TfidfVectorizer,
                top_n: int = 12) -> list[list[str]]:
    vocab = np.array(vectorizer.get_feature_names_out())
    out = []
    for topic in lda.components_:
        idx = topic.argsort()[::-1][:top_n]
        out.append(vocab[idx].tolist())
    return out


class JournalFinder:
    """Eğitilmiş TF-IDF + LDA modelini sarmalayarak sorgular için dergi sıralaması yapar."""

    def __init__(self,
                 vectorizer: TfidfVectorizer,
                 lda: LatentDirichletAllocation,
                 journal_ids: np.ndarray,
                 journal_tfidf: sparse.csr_matrix,
                 journal_topics: np.ndarray,
                 journal_names: dict[int, str],
                 tfidf_weight: float = 0.7):
        self.vectorizer    = vectorizer
        self.lda           = lda
        self.journal_ids   = journal_ids
        self.journal_tfidf = journal_tfidf
        self.journal_topics = normalize(journal_topics, norm="l2", axis=1)
        self.journal_names  = journal_names
        self.tfidf_weight   = tfidf_weight

    @classmethod
    def fit(cls, corpus: Corpus, n_topics: int = 25) -> "JournalFinder":
        docs = build_documents(corpus.articles)
        vec, tfidf = fit_tfidf(docs)
        lda = fit_topic_model(tfidf, n_topics=n_topics)

        pids, jtfidf = journal_profiles(tfidf, corpus.articles["publication_id"].to_numpy())

        # Her dergi için ortalama konu dağılımı -> "konu parmak izi"
        article_topics = lda.transform(tfidf)
        df = pd.DataFrame(article_topics)
        df["pid"] = corpus.articles["publication_id"].to_numpy()
        jtopics = df.groupby("pid").mean().loc[pids].to_numpy()

        names = dict(zip(corpus.journals["publication_id"], corpus.journals["journal"]))
        return cls(vec, lda, pids, jtfidf, jtopics, names)

    def rank(self, abstract: str, top_k: int = 5) -> pd.DataFrame:
        if not abstract or not abstract.strip():
            raise ValueError("Özet boş olamaz.")

        doc = clean_text(abstract)
        q_tfidf = self.vectorizer.transform([doc])
        sim_tfidf = (self.journal_tfidf @ q_tfidf.T).toarray().ravel()

        q_topics = self.lda.transform(q_tfidf)
        q_topics = normalize(q_topics, norm="l2", axis=1)
        sim_topic = (self.journal_topics @ q_topics.T).ravel()

        score = self.tfidf_weight * sim_tfidf + (1 - self.tfidf_weight) * sim_topic
        order = np.argsort(score)[::-1][:top_k]

        return pd.DataFrame({
            "rank":      np.arange(1, len(order) + 1),
            "journal":   [self.journal_names[self.journal_ids[i]] for i in order],
            "score":     score[order],
            "tfidf_sim": sim_tfidf[order],
            "topic_sim": sim_topic[order],
        })


def cluster_journals_ward(journal_topics: np.ndarray, n_clusters: int = 12) -> np.ndarray:
    """Dergileri konu matrisi üzerinde Ward aglomeratif kümelemeyle grupla (k-means değil)."""
    from sklearn.cluster import AgglomerativeClustering
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    return model.fit_predict(journal_topics)


if __name__ == "__main__":
    print("Korpus yükleniyor...")
    corpus = load_corpus()
    print(f"  {len(corpus.articles):,} makale, {len(corpus.journals)} dergi")

    print("Model eğitiliyor...")
    finder = JournalFinder.fit(corpus, n_topics=25)

    sample = corpus.articles.sample(1, random_state=0).iloc[0]
    print(f"\nSorgu başlığı: {sample['title'][:100]}")
    print(f"Gerçek dergi : {sample['journal']}\n")
    print(finder.rank(sample["abstract"]).to_string(index=False))
