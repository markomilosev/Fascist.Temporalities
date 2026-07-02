Fascist.Temporalities

Computational text analysis of temporal orientation (references to the past vs. the future) in early Italian Fascist political discourse, drawn from Benito Mussolini's newspaper Il Popolo d'Italia (1919–1922). The repository contains the scripts used to extract a corpus of articles, classify sentences by temporal orientation, deduplicate near-identical passages, run topic modeling on the resulting subsets, and generate summary visualizations.

Repository structure

ScriptPurposepdf_extraction.pyParses a raw OCR/plain-text transcript of newspaper articles into a structured table (title, article text, author, source line) using regular expressions, and saves it as a CSV file.Mussolini_past_future_extractor.pyCore temporal-classification pipeline. Splits a corpus text file into individual dated documents, uses spaCy's Italian pipeline to segment sentences, and scores each sentence (plus surrounding context) as Past, Future, or Mixed using a combination of lexical markers, verb tense/lemma morphology, and detected year references. Outputs a row-level CSV with scores, labels, and detection methods.duplicate_cleaner.pyRemoves near-duplicate rows from the classified corpus by detecting shared consecutive n‑word sequences between nearby rows, keeping the longer/more complete version. Also includes utility routines for tallying label counts and splitting the corpus into separate Past/Future subsets.BertTOPIC.pyRuns BERTopic topic modeling on the Future-labeled sentences, using a multilingual sentence-embedding model and a custom Italian stopword list. Produces per-sentence topic assignments, a topic summary table, representative documents per topic, four interactive HTML visualizations (intertopic distance map, hierarchy, keyword bar chart, heatmap), and a version of the topic table with manually assigned topic labels.visualizations.pyGenerates publication-style pie charts (Matplotlib) summarizing the manually coded thematic categories found within the Past- and Future-labeled portions of the corpus.

Pipeline / workflow


Extraction — pdf_extraction.py turns a raw text transcript of digitized newspaper pages into a structured article table.
Temporal classification — Mussolini_past_future_extractor.py reads the assembled corpus, splits it into dated articles and sentences, and classifies each sentence-in-context as Past-, Future-, or Mixed-oriented, saving results to CSV.
Cleaning — duplicate_cleaner.py removes near-duplicate/overlapping context windows and splits the cleaned data into Past and Future subsets.
Topic modeling — BertTOPIC.py fits a BERTopic model over the Future-labeled paragraphs to identify recurring thematic clusters (e.g., anti-Bolshevism, Fascist ideology, labor conflict, war and nationalism).
Visualization — visualizations.py produces pie charts summarizing the relative weight of manually reviewed thematic categories within the Past and Future subsets.


Requirements


Python ≥ 3.10
Core libraries: pandas, nltk, spacy (with the it_core_news_lg Italian pipeline), bertopic, sentence-transformers, scikit-learn, matplotlib
The spaCy Italian model must be downloaded separately: python -m spacy download it_core_news_lg
NLTK's Italian stopword corpus is downloaded automatically at runtime (nltk.download("stopwords"))


See the specifications paragraph below for exact version numbers suitable for citation in an academic methods section.

Usage notes


The scripts currently use hardcoded, machine-specific file paths (e.g., B:\Articles\Mussolini time\Corpus\..., D:\Mussolini revolution paper\...). Update the INPUT_FILE, INPUT_PATH, and OUTPUT_FILE/OUTPUT_DIR constants near the top of each script before running.
Scripts are intended to be run in sequence (extraction → classification → cleaning → topic modeling → visualization), with each step consuming the file produced by the previous one.
duplicate_cleaner.py contains multiple utility blocks (label counting, subset splitting, and manual-label tallying); comment/uncomment the relevant section depending on which step you need.
Corpus data itself is not included in this repository.


License

No license file is currently included in the repository; please contact the repository owner regarding reuse and citation.
