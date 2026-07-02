import pandas as pd
import nltk
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from nltk.corpus import stopwords

nltk.download("stopwords")

# ── Paths ──────────────────────────────────────────────────────────────────────
INPUT_PATH  = "B:\\Articles\\Mussolini time\\Corpus\\future_rows.xlsx"
OUTPUT_DIR  = "B:\\Articles\\Mussolini time\\Corpus\\"

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_excel(INPUT_PATH)
df = df.dropna(subset=["Sentence_Larger_Context"])
documents = df["Sentence_Larger_Context"].astype(str).tolist()
print(f"Loaded {len(documents)} paragraphs.")

# ── Stopwords ──────────────────────────────────────────────────────────────────
custom_words_to_remove = [
    # Articles / prepositions / conjunctions
    "di", "che", "la", "il", "le", "gli", "lo", "li",
    "del", "della", "dei", "degli", "dell", "dalle", "dalla", "dal", "dagli",
    "un", "una", "uno",
    "per", "con", "tra", "fra", "su", "in", "a", "e", "o",
    "al", "alla", "agli", "alle", "nel", "nella", "negli", "nelle",
    "dal", "dallo", "dalla", "dagli", "dalle",
    "col", "coi",
    # Roman numerals
    "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
    "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx",
    "xxi", "xxii", "xxiii", "xxiv", "xxv",

    # Arabic numerals as strings (extend range as needed)
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
    "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
    "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31",

    # Italian months
    "gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "dã", "ogni", "fa", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove", "dieci",   
    "luglio", "agosto", "settembre", "ottobre", "novembre", "dicembre",

    # Abbreviated months (common in period press)
    "gen", "feb", "mar", "apr", "mag", "giu",
    "lug", "ago", "set", "ott", "nov", "dic",


    # Common function words
    "non", "si", "ci", "vi", "ne", "mi", "ti", "de", "deve", "sarã", "politica", "situazione",
    "come", "sono", "anche", "ha", "hanno", "essere", "era", "stato",
    "sua", "suo", "suoi", "sue", "loro",
    "questo", "questa", "questi", "queste", "quello", "quella", "quelli", "quelle",
    "ma", "se", "quando", "dove", "mentre", "perché", "però", "quindi",
    # Clean and encoding-broken forms of common words
    "più", "piu", "piã¹",
    "può", "puo", "puã²",
    "già", "gia", "giã",
    "perché", "perche", "perchã",
    "così", "cosi", "cosã",
    "è", "ã",
    # Names to suppress
    "mussolini", "benito", "musso", "lini", "italiani",
    # Newspaper / publication names
    "popolo", "italia", "avanti", "giornale",
    # OCR / formatting artifacts
    "pagina", "pagine", "numero", "giorno",
    # Years (add more as needed)
    "1919", "1920", "1921", "1922",
]

italian_stopwords = stopwords.words("italian")
all_stopwords = list(set(italian_stopwords + custom_words_to_remove))

# ── Vectorizer ─────────────────────────────────────────────────────────────────
vectorizer_model = CountVectorizer(
    stop_words=all_stopwords,
    ngram_range=(1, 2),
    min_df=2,
)

# ── Embedding model ────────────────────────────────────────────────────────────
embedding_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# ── BERTopic model ─────────────────────────────────────────────────────────────
topic_model = BERTopic(
    embedding_model=embedding_model,
    vectorizer_model=vectorizer_model,
    language="multilingual",
    min_topic_size=15,       # raised from 8; adjust for desired granularity
    calculate_probabilities=True,
    verbose=True,
)

# ── Fit ────────────────────────────────────────────────────────────────────────
topics, probs = topic_model.fit_transform(documents)

# ── Update topic representations with the correct vectorizer ───────────────────
# NOTE: update_topics() modifies the model in place and returns None.
# Do NOT assign its return value — topics variable stays as-is from fit_transform.
topic_model.update_topics(
    documents,
    topics,
    vectorizer_model=vectorizer_model,
)

# ── Attach results to dataframe ────────────────────────────────────────────────
df["Topic"] = topics
df["Topic_Probability"] = [
    max(p) if p is not None else None for p in probs
]

# ── Save paragraph-topic assignments ──────────────────────────────────────────
df.to_excel(OUTPUT_DIR + "bertopic_paragraph_results.xlsx", index=False)
print("Saved paragraph-topic assignments.")

# ── Save topic summary ─────────────────────────────────────────────────────────
topic_info = topic_model.get_topic_info()
topic_info.to_excel(OUTPUT_DIR + "bertopic_topic_summary.xlsx", index=False)
print("Saved topic summary.")

print("\nTop Topics:\n")
print(topic_info.head(20))

# ── Save representative documents ─────────────────────────────────────────────
rep_docs = topic_model.get_representative_docs()
with open(OUTPUT_DIR + "representative_documents.txt", "w", encoding="utf-8") as f:
    for topic_num, docs in rep_docs.items():
        f.write(f"\n\n========== TOPIC {topic_num} ==========\n")
        for i, doc in enumerate(docs[:5]):
            f.write(f"\n--- Document {i+1} ---\n")
            f.write(doc)
            f.write("\n")
print("Saved representative documents.")

# ── Visualizations ─────────────────────────────────────────────────────────────
fig1 = topic_model.visualize_topics()
fig1.write_html(OUTPUT_DIR + "intertopic_distance_map.html")

fig2 = topic_model.visualize_hierarchy()
fig2.write_html(OUTPUT_DIR + "topic_hierarchy.html")

fig3 = topic_model.visualize_barchart(top_n_topics=15)
fig3.write_html(OUTPUT_DIR + "topic_keywords.html")

fig4 = topic_model.visualize_heatmap()
fig4.write_html(OUTPUT_DIR + "topic_heatmap.html")

print("Visualization HTML files saved.")

# ── Custom labels (extend this dict with all your labeled topics) ──────────────
custom_labels = {
    0:  "Anti-Bolshevism",
    1:  "Fascist Ideology",
    2:  "Labor Conflict",
    3:  "War and Nationalism",
}

topic_model.set_topic_labels(custom_labels)

labeled_info = topic_model.get_topic_info()
labeled_info.to_excel(OUTPUT_DIR + "bertopic_topic_summary_labeled.xlsx", index=False)
print("Finished.")