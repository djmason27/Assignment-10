# Assignment 10: NLTK Text Analysis

## Purpose

This project compares four text files with NLTK. It tokenizes the texts, removes English stop words for topic-focused token lists, applies Porter stemming and WordNet lemmatization, counts named-entity mentions, lists frequent trigrams, and compares Text_4 with the first three texts using trigram cosine similarity.

The top words and named entities are evidence for a human subject interpretation. The program does not guess a subject automatically. A highest trigram similarity is only a possible author match; it cannot prove who wrote a text.

## Files

Place Text_1.txt, Text_2.txt, Text_3.txt, and Text_4.txt in this folder. The included files are the inputs provided with the assignment.

Project files:

- nltk_analysis.py — analysis classes and command-line entry point.
- requirements.txt — NLTK dependency.
- AI_CHAT_LOG.md — record of generative AI assistance for course transparency.
- analysis_report.txt — created when the program runs.

## Run

Install the course library:

    python -m pip install -r requirements.txt

Run the analysis from this folder:

    python nltk_analysis.py

The first run downloads the NLTK language data packages if they are missing. An internet connection is needed for those downloads. The report prints in the terminal and is saved to analysis_report.txt. To use another input folder or change the number of results:

    python nltk_analysis.py --input-dir path/to/texts --top 20 --output analysis_report.txt

## Class design and implementation

### TextAnalyzer

One TextAnalyzer object represents one input text.

Attributes:

- path: Path to the text file.
- top_n: Number of frequent results to display.
- text: Full text loaded from the file.
- sentences: Sentences returned by NLTK sentence tokenization.
- tokens: Lowercase alphabetic word tokens before stop-word removal.
- content_tokens: Tokens remaining after English stop-word removal.
- stemmed_tokens: Content tokens reduced by NLTK's PorterStemmer.
- lemmatized_tokens: Content tokens reduced with WordNetLemmatizer and POS tags.
- entity_mentions: Named-entity phrase and entity-type pairs detected by NLTK.
- trigram_counts: Frequency Counter for three-word sequences; stop words are kept here.

Methods:

- analyze(stop_words): Reads the file and fills the analysis attributes.
- _find_entities(tokenized_sentences): Uses NLTK POS tagging and ne_chunk to find entity mentions.
- top_tokens(tokens): Returns the most frequent tokens with counts.
- unique_entity_count(): Counts distinct entity phrases without regard to capitalization.

### NltkProject

NltkProject coordinates the four TextAnalyzer objects and creates the report.

Attributes:

- input_dir: Folder containing the four input files.
- top_n: Number of frequent words and trigrams to report.
- analyzers: Mapping from each input filename to its TextAnalyzer.
- stop_words: NLTK's English stop-word set.

Methods:

- run(): Checks NLTK resources, analyzes each file, and returns the report.
- cosine_similarity(first, second): Computes cosine similarity between two trigram frequency vectors.
- author_comparison(): Ranks Text_1 through Text_3 by similarity to Text_4.
- make_report(): Formats the token lists, entity counts, trigrams, and comparison scores.
- _format_counts(pairs): Formats frequency/count pairs for display.

## How to interpret the results

Use the lemmatized content words and the named entities together to identify each text's subject. Compare the top trigrams and similarity scores for the possible author match. Similar subject matter can produce similar phrases, so review the shared trigrams and the texts themselves before making a final claim.

The supplied texts appear to make Text_1, Text_2, and Text_3 variations on Romeo and Juliet, while Text_4 is a separate fantasy narrative. A preliminary trigram comparison places Text_1 closest to Text_4, but the scores are very low and do not establish a common author. See INTERPRETATION.md for this cautious reading; confirm it against analysis_report.txt after running the program.

## Limitations

- NLTK's named-entity chunker may miss names, mislabel names, or treat repeated mentions as separate occurrences. The report therefore gives both total mentions and distinct entity phrases.
- Stop words are removed from the token rankings to make topic terms easier to see, but kept in trigrams because common grammatical sequences may reveal writing patterns.
- Porter stemming can produce shortened word forms that are not real words. Lemmatization depends on POS tags and WordNet's vocabulary.
- Cosine similarity compares trigram counts only. It is affected by topic, length, and repeated phrasing and cannot verify authorship.
- The subject interpretation is intentionally left to the analyst; keywords and entity counts are evidence, not a complete understanding of a text.
- NLTK model and corpus downloads require network access on the first run.
