import re
import csv
from pathlib import Path

import spacy

# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = "B:\\Articles\\Mussolini time\\Corpus\\Corpus.txt"       # Single txt file
OUTPUT_FILE = "B:\\Articles\\Mussolini time\\Corpus\\italian_temporal_analysis.csv"

# Context settings
USE_SENTENCE_CONTEXT = True
USE_WORD_WINDOW_CONTEXT = False
CONTEXT_WINDOW = 50

# Score threshold
MIN_SCORE = 2

# Minimum sentence length (in tokens) to avoid fragments
MIN_SENTENCE_TOKENS = 6

# Fixed reference year: sentences are scored relative to the
# start of the corpus window, not today's date
REFERENCE_YEAR = 1919

# Years considered "historically distant" past (e.g. ancient Rome,
# Risorgimento) vs recent historical past (e.g. WWI)
HISTORICAL_THRESHOLD = 1900

# =========================================================
# LOAD SPACY ITALIAN MODEL
# =========================================================
# Install:
# pip install spacy
# python -m spacy download it_core_news_lg

nlp = spacy.load("it_core_news_lg")

# =========================================================
# TEMPORAL LEXICONS
# =========================================================

PAST_MARKERS = {
    "ieri",
    "prima",
    "precedentemente",
    "storicamente",
    "anticamente",
    "un tempo",
    "una volta",
    "in passato",
    "anni fa",
    "tempo fa",
    "allora",
    "già",
    "nei secoli",
    "nell'antichità",
    "all'epoca",
    "nel passato",
    "ab antico",
    "un'epoca",
    "a quei tempi",
    "in quell'epoca",
    "nei tempi",
    "secoli fa",
    "in origine",
    "originariamente",
    "dapprima",
    "fino ad oggi",
    "fino ad ora",
    "sinora",
    "finora",
}

FUTURE_MARKERS = {
    "domani",
    "presto",
    "successivamente",
    "prossimamente",
    "in futuro",
    "più tardi",
    "nei prossimi anni",
    "nell'avvenire",
    "avvenire",
    "un giorno",
    "in seguito",
    "col tempo",
    "tra poco",
    "a breve",
    "prossimo",
    "verrà",
    "verranno",
    "sarà",
    "saranno",
    "nel futuro",
    "per il futuro",
    "nei prossimi",
    "nel prossimo",
    "domani l'altro",
}

PAST_LEMMAS = {
    "ricordare",
    "nascere",
    "tramontare",
    "decadere",
    "cadere",
    "fondare",
    "conquistare",
    "gloriarsi",
    "rinascere",
    "perire",
    "sorgere",
    "dominare",
    "regnare",
    "combattere",
    "vincere",
    "perdere",
    "tradire",
    "sacrificare",
    "lottare",
    "resistere",
    "subire",
}

FUTURE_LEMMAS = {
    "prevedere",
    "progettare",
    "costruire",
    "sviluppare",
    "programmare",
    "intendere",
    "volere",
    "dovere",
    "potere",
    "realizzare",
    "sperare",
    "auspicare",
    "promettere",
    "affermare",
    "annunciare",
    "creare",
    "forgiare",
    "edificare",
    "preparare",
    "conquistare",
    "marciare",
    "avanzare",
    "rinnovare",
    "trasformare",
    "rigenerare",
}

YEAR_PATTERN = r"\b(1[0-9]{3})\b"

# =========================================================
# ITALIAN MONTH NAMES
# =========================================================

MONTH_MAP = {
    "gennaio": 1,  "febbraio": 2, "marzo": 3,    "aprile": 4,
    "maggio": 5,   "giugno": 6,   "luglio": 7,   "agosto": 8,
    "settembre": 9,"ottobre": 10, "novembre": 11, "dicembre": 12
}

# =========================================================
# DOCUMENT SPLITTING
# =========================================================

def split_into_documents(text):
    """
    Split the full corpus into individual documents.
    Each document ends with a 'Da Il Popolo d'Italia' source line.
    Returns a list of (doc_text, source_line) tuples.
    """

    source_pattern = re.compile(
        r"(Content from)",
        re.IGNORECASE
    )

    documents = []
    last_end = 0

    for match in source_pattern.finditer(text):
        chunk = text[last_end:match.end()].strip()
        source_line = match.group(1).strip()

        if chunk:
            documents.append((chunk, source_line))

        last_end = match.end()

    # Catch any trailing text after the last source line
    trailing = text[last_end:].strip()
    if trailing:
        documents.append((trailing, "Unknown"))

    return documents


# =========================================================
# DATE EXTRACTION
# =========================================================

def extract_date(source_line):
    """
    Extract day, month, and year from a source line like:
    "Da Il Popolo d'Italia, N. 84, 25 marzo 1919, VI."
    Returns (day, month_int, year_int) or (None, None, None).
    """

    date_pattern = re.compile(
        r"(\d{1,2})\s+(" + "|".join(MONTH_MAP.keys()) + r")\s+(\d{4})",
        re.IGNORECASE
    )

    match = date_pattern.search(source_line.lower())

    if match:
        day   = int(match.group(1))
        month = MONTH_MAP[match.group(2).lower()]
        year  = int(match.group(3))
        return day, month, year

    return None, None, None


# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\u00ad", "")  # soft hyphens from OCR
    text = text.replace("- ", "")
    return text.strip()


# =========================================================
# TEMPORAL CLASSIFICATION
# =========================================================

def classify_text(text_string):
    """
    Run temporal classification on an arbitrary text string.
    Parses it through spaCy, then scores across all tokens.
    Returns a classification dict or None if below threshold.
    """

    past_score = 0
    future_score = 0
    detection_methods = []

    text_lower = text_string.lower()

    # Minimum length filter: count non-space tokens
    context_doc = nlp(text_string)
    token_count = sum(1 for token in context_doc if not token.is_space)
    if token_count < MIN_SENTENCE_TOKENS:
        return None

    # --------------------------------------------------
    # Temporal markers
    # --------------------------------------------------

    for marker in PAST_MARKERS:
        if marker in text_lower:
            past_score += 2
            detection_methods.append(f"past_marker:{marker}")

    for marker in FUTURE_MARKERS:
        if marker in text_lower:
            future_score += 2
            detection_methods.append(f"future_marker:{marker}")

    # --------------------------------------------------
    # Verb morphology + lemmas
    # --------------------------------------------------

    for token in context_doc:

        morph = str(token.morph)

        if token.pos_ not in {"VERB", "AUX"}:
            continue

        if "Tense=Fut" in morph:
            future_score += 3
            detection_methods.append("future_tense")

        if "Tense=Past" in morph or "Tense=Imp" in morph:
            past_score += 3
            detection_methods.append("past_tense")


        lemma = token.lemma_.lower()

        if lemma in PAST_LEMMAS:
            past_score += 1
            detection_methods.append(f"past_lemma:{lemma}")

        if lemma in FUTURE_LEMMAS:
            future_score += 1
            detection_methods.append(f"future_lemma:{lemma}")

    # --------------------------------------------------
    # Year detection
    # --------------------------------------------------

    detected_years = re.findall(YEAR_PATTERN, text_string)

    for year in detected_years:

        year_int = int(year)

        if year_int < REFERENCE_YEAR:
            if year_int < HISTORICAL_THRESHOLD:
                past_score += 3
                detection_methods.append(f"ancient_year:{year}")
            else:
                past_score += 2
                detection_methods.append(f"past_year:{year}")

        elif year_int > REFERENCE_YEAR:
            future_score += 2
            detection_methods.append(f"future_year:{year}")

    # --------------------------------------------------
    # Require at least one verb
    # --------------------------------------------------

    has_verb = any(
        token.pos_ in {"VERB", "AUX"}
        for token in context_doc
    )

    if not has_verb:
        return None

    # --------------------------------------------------
    # Final classification
    # --------------------------------------------------

    label = None
    confidence = max(past_score, future_score)

    if past_score >= MIN_SCORE and future_score < MIN_SCORE:
        label = "Past"
    elif future_score >= MIN_SCORE and past_score < MIN_SCORE:
        label = "Future"
    elif past_score >= MIN_SCORE and future_score >= MIN_SCORE:
        label = "Mixed"

    if label is None:
        return None

    return {
        "label":        label,
        "past_score":   past_score,
        "future_score": future_score,
        "confidence":   confidence,
        "methods":      "; ".join(sorted(set(detection_methods))),
        "years":        "; ".join(detected_years)
    }


# =========================================================
# CONTEXT EXTRACTION
# =========================================================

def get_word_window_context(doc_tokens, start_idx, end_idx):
    left  = max(0, start_idx - CONTEXT_WINDOW)
    right = min(len(doc_tokens), end_idx + CONTEXT_WINDOW)
    return " ".join([t.text for t in doc_tokens[left:right]])


def get_sentence_context(sentences, idx):
    prev_sent    = sentences[idx - 1].text.strip() if idx > 0 else ""
    current_sent = sentences[idx].text.strip()
    next_sent    = sentences[idx + 1].text.strip() if idx < len(sentences) - 1 else ""
    return f"{prev_sent} {current_sent} {next_sent}".strip()


# =========================================================
# MAIN PROCESSING
# =========================================================

print(f"Reading: {INPUT_FILE}")
raw_text = Path(INPUT_FILE).read_text(encoding="utf-8")

print("Splitting into documents...")
documents = split_into_documents(raw_text)
print(f"Documents found: {len(documents)}")

results = []
global_sentence_id = 0

for doc_idx, (doc_text, source_line) in enumerate(documents):

    # Extract date from source line
    day, month, year = extract_date(source_line)

    date_str = (
        f"{year}-{month:02d}-{day:02d}"
        if all(v is not None for v in [day, month, year])
        else "Unknown"
    )

    # Normalize and process chunk
    clean_text = normalize_text(doc_text)

    if not clean_text:
        continue

    doc        = nlp(clean_text)
    sentences  = list(doc.sents)
    all_tokens = list(doc)

    for local_idx, sent in enumerate(sentences):

        # Build context string first
        if USE_SENTENCE_CONTEXT:
            larger_context = get_sentence_context(sentences, local_idx)
        elif USE_WORD_WINDOW_CONTEXT:
            larger_context = get_word_window_context(
                all_tokens, sent.start, sent.end
            )
        else:
            larger_context = sent.text.strip()

        # Classify on the context string, not the sentence
        classification = classify_text(larger_context)

        if classification is None:
            global_sentence_id += 1
            continue

        results.append({
            "Sentence_ID":             global_sentence_id,
            "Document_ID":             doc_idx + 1,
            "Source_Line":             source_line,
            "Date":                    date_str,
            "Year":                    year  if year  is not None else "Unknown",
            "Month":                   month if month is not None else "Unknown",
            "Sentence_Larger_Context": larger_context,
            "Label":                   classification["label"],
            "Past_Score":              classification["past_score"],
            "Future_Score":            classification["future_score"],
            "Confidence":              classification["confidence"],
            "Detected_Years":          classification["years"],
            "Detection_Methods":       classification["methods"],
        })

        global_sentence_id += 1

    # Progress indicator every 100 documents
    if (doc_idx + 1) % 100 == 0:
        print(f"  Processed {doc_idx + 1}/{len(documents)} documents...")

# =========================================================
# SAVE CSV
# =========================================================

fieldnames = [
    "Sentence_ID",
    "Document_ID",
    "Source_Line",
    "Date",
    "Year",
    "Month",
    "Sentence_Larger_Context",
    "Label",
    "Past_Score",
    "Future_Score",
    "Confidence",
    "Detected_Years",
    "Detection_Methods",
]

with open(OUTPUT_FILE, "w", newline="", encoding="utf-8") as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    writer.writeheader()
    for row in results:
        writer.writerow(row)

# =========================================================
# SUMMARY
# =========================================================

label_counts = {}
year_counts  = {}

for row in results:
    label_counts[row["Label"]] = label_counts.get(row["Label"], 0) + 1
    y = str(row["Year"])
    year_counts[y] = year_counts.get(y, 0) + 1

print("\n===================================")
print(f"Documents processed:   {len(documents)}")
print(f"Sentences extracted:   {len(results)}")
print(f"  Past:                {label_counts.get('Past',   0)}")
print(f"  Future:              {label_counts.get('Future', 0)}")
print(f"  Mixed:               {label_counts.get('Mixed',  0)}")
print("\nExtracted sentences by year:")
for y in sorted(year_counts):
    print(f"  {y}: {year_counts[y]}")
print(f"\nOutput saved to: {OUTPUT_FILE}")
print("===================================")

import pandas as pd
import re
from difflib import SequenceMatcher

# =========================================================
# Duplicate Cleaner for Italian Temporal Analysis CSV
# =========================================================

INPUT_FILE = r"B:\\Articles\\Mussolini time\\Corpus\\italian_temporal_analysis_cleaned.csv"
OUTPUT_FILE = r"B:\\Articles\\Mussolini time\\Corpus\\italian_temporal_analysis_cleaned_test1.csv"
COLUMN_NAME = "Sentence_Larger_Context"


WINDOW_SIZE = 5

# Minimum number of consecutive shared words
MIN_SHARED_SEQUENCE = 5

# Ignore very short rows
MIN_ROW_WORDS = 8

# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text):
    """
    Normalize text for overlap comparison.
    """

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove punctuation
    text = re.sub(r"[^\w\s]", " ", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =========================================================
# TOKENIZATION
# =========================================================

def tokenize(text):
    return text.split()


# =========================================================
# CONSECUTIVE OVERLAP CHECK
# =========================================================

def has_shared_sequence(tokens1, tokens2, min_len=5):
    """
    Returns True if the two token lists share
    a consecutive sequence of at least min_len words.
    """

    set2 = set()

    # Build all min_len chunks from tokens2
    for i in range(len(tokens2) - min_len + 1):
        chunk = tuple(tokens2[i:i + min_len])
        set2.add(chunk)

    # Check chunks from tokens1
    for i in range(len(tokens1) - min_len + 1):
        chunk = tuple(tokens1[i:i + min_len])

        if chunk in set2:
            return True

    return False


# =========================================================
# LOAD CSV
# =========================================================

print("Loading CSV...")

df = pd.read_csv(INPUT_FILE, encoding="utf-8")

if COLUMN_NAME not in df.columns:
    raise ValueError(f"Column '{COLUMN_NAME}' not found.")

print(f"Rows loaded: {len(df)}")

# =========================================================
# NORMALIZE + TOKENIZE ONCE
# =========================================================

print("Normalizing and tokenizing...")

normalized = (
    df[COLUMN_NAME]
    .fillna("")
    .astype(str)
    .apply(normalize_text)
)

tokenized = normalized.apply(tokenize)

# =========================================================
# FIND REDUNDANT ROWS
# =========================================================

rows_to_delete = set()

total_rows = len(df)

print("Scanning for overlapping rows...")

for i in range(total_rows):

    if i % 1000 == 0:
        print(f"Processing row {i}/{total_rows}")

    if i in rows_to_delete:
        continue

    tokens_i = tokenized.iloc[i]

    if len(tokens_i) < MIN_ROW_WORDS:
        continue

    start = max(0, i - WINDOW_SIZE)
    end = min(total_rows, i + WINDOW_SIZE + 1)

    for j in range(start, end):

        if i == j:
            continue

        if j in rows_to_delete:
            continue

        tokens_j = tokenized.iloc[j]

        if len(tokens_j) < MIN_ROW_WORDS:
            continue

        # =================================================
        # CHECK FOR SHARED CONSECUTIVE WORD SEQUENCE
        # =================================================

        overlap_found = has_shared_sequence(
            tokens_i,
            tokens_j,
            MIN_SHARED_SEQUENCE
        )

        if overlap_found:

            len_i = len(tokens_i)
            len_j = len(tokens_j)

            # Keep longer row
            if len_i > len_j:

                rows_to_delete.add(j)

            elif len_j > len_i:

                rows_to_delete.add(i)
                break

            else:
                # Same length -> keep first
                if j > i:
                    rows_to_delete.add(j)

# =========================================================
# REMOVE ROWS
# =========================================================

print(f"\nRows marked for deletion: {len(rows_to_delete)}")

clean_df = df.drop(index=list(rows_to_delete))

print(f"Remaining rows: {len(clean_df)}")

# =========================================================
# SAVE OUTPUT
# =========================================================

clean_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("\nDone.")
print(f"Saved cleaned CSV to:\n{OUTPUT_FILE}")