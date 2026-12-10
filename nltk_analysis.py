"""Compare four texts with NLTK token, entity, and trigram analysis."""

from collections import Counter
from pathlib import Path
import argparse
import math
import sys

import nltk
from nltk import ne_chunk, pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.util import ngrams


FILES = ("Text_1.txt", "Text_2.txt", "Text_3.txt", "Text_4.txt")
RESOURCES = (
    ("tokenizers/punkt_tab/english", "punkt_tab"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("chunkers/maxent_ne_chunker_tab", "maxent_ne_chunker_tab"),
    ("corpora/words", "words"),
)


def ensure_nltk_resources():
    """Download required NLTK data packages when they are not installed."""
    for resource_path, package in RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if not nltk.download(package, quiet=True):
                raise RuntimeError(
                    "Could not download NLTK resource: " + package
                    + ". Run this project where NLTK data downloads are available."
                )
            try:
                nltk.data.find(resource_path)
            except LookupError as error:
                raise RuntimeError(
                    "NLTK resource was not found after download: " + package
                ) from error


def wordnet_pos(tag):
    """Convert a Penn Treebank POS tag to a WordNet POS tag."""
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


class TextAnalyzer:
    """Load and analyze one text file."""

    def __init__(self, path, top_n=20):
        self.path = Path(path)
        self.top_n = top_n
        self.text = ""
        self.sentences = []
        self.tokens = []
        self.content_tokens = []
        self.stemmed_tokens = []
        self.lemmatized_tokens = []
        self.entity_mentions = []
        self.trigram_counts = Counter()

    def analyze(self, stop_words):
        """Read the file and calculate tokens, named entities, and trigrams."""
        if not self.path.is_file():
            raise FileNotFoundError("Required input file was not found: " + str(self.path))
        self.text = self.path.read_text(encoding="utf-8-sig")
        if not self.text.strip():
            raise ValueError("Input file is empty: " + self.path.name)

        self.sentences = sent_tokenize(self.text)
        tokenized_sentences = [word_tokenize(sentence) for sentence in self.sentences]
        self.tokens = [
            token.lower()
            for sentence_tokens in tokenized_sentences
            for token in sentence_tokens
            if token.isalpha()
        ]
        self.content_tokens = [token for token in self.tokens if token not in stop_words]

        stemmer = PorterStemmer()
        self.stemmed_tokens = [stemmer.stem(token) for token in self.content_tokens]

        tagged_content = pos_tag(self.content_tokens)
        lemmatizer = WordNetLemmatizer()
        self.lemmatized_tokens = [
            lemmatizer.lemmatize(token, wordnet_pos(tag))
            for token, tag in tagged_content
        ]

        self.entity_mentions = self._find_entities(tokenized_sentences)
        for sentence_tokens in tokenized_sentences:
            words = [token.lower() for token in sentence_tokens if token.isalpha()]
            self.trigram_counts.update(ngrams(words, 3))

    def _find_entities(self, tokenized_sentences):
        """Return named-entity phrases found by NLTK's pretrained chunker."""
        mentions = []
        for sentence_tokens in tokenized_sentences:
            if not sentence_tokens:
                continue
            tree = ne_chunk(pos_tag(sentence_tokens), binary=False)
            for node in tree:
                if isinstance(node, nltk.Tree):
                    phrase = " ".join(word for word, _tag in node.leaves())
                    mentions.append((phrase, node.label()))
        return mentions

    def top_tokens(self, tokens):
        """Return the most common token/count pairs for a token list."""
        return Counter(tokens).most_common(self.top_n)

    def unique_entity_count(self):
        """Count distinct entity names, case-insensitively."""
        return len({phrase.casefold() for phrase, _label in self.entity_mentions})


class NltkProject:
    """Coordinate analysis of the four assignment texts and compare trigrams."""

    def __init__(self, input_dir, top_n=20):
        self.input_dir = Path(input_dir)
        self.top_n = top_n
        self.analyzers = {}
        self.stop_words = set()

    def run(self):
        """Analyze all four required files and return the report text."""
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        for filename in FILES:
            analyzer = TextAnalyzer(self.input_dir / filename, self.top_n)
            analyzer.analyze(self.stop_words)
            self.analyzers[filename] = analyzer
        return self.make_report()

    @staticmethod
    def cosine_similarity(first, second):
        """Compare trigram-frequency vectors using cosine similarity."""
        shared_keys = set(first) | set(second)
        dot_product = sum(first[key] * second[key] for key in shared_keys)
        first_length = math.sqrt(sum(value * value for value in first.values()))
        second_length = math.sqrt(sum(value * value for value in second.values()))
        if not first_length or not second_length:
            return 0.0
        return dot_product / (first_length * second_length)

    def author_comparison(self):
        """Rank Text_1 through Text_3 by trigram similarity to Text_4."""
        fourth = self.analyzers["Text_4.txt"].trigram_counts
        scores = [
            (filename, self.cosine_similarity(self.analyzers[filename].trigram_counts, fourth))
            for filename in FILES[:3]
        ]
        return sorted(scores, key=lambda item: item[1], reverse=True)

    def make_report(self):
        """Format all requested counts and comparison results as readable text."""
        lines = ["ASSIGNMENT 10: NLTK TEXT ANALYSIS", "=" * 38]
        for filename in FILES:
            analyzer = self.analyzers[filename]
            entities = Counter(
                (phrase, label) for phrase, label in analyzer.entity_mentions
            )
            lines.extend([
                "",
                filename,
                "-" * len(filename),
                "Top 20 content tokens after stop-word removal (surface forms):",
                self._format_counts(analyzer.top_tokens(analyzer.content_tokens)),
                "Top 20 stems:",
                self._format_counts(analyzer.top_tokens(analyzer.stemmed_tokens)),
                "Top 20 lemmatized tokens:",
                self._format_counts(analyzer.top_tokens(analyzer.lemmatized_tokens)),
                "Named entity mentions: " + str(len(analyzer.entity_mentions)),
                "Distinct named entities: " + str(analyzer.unique_entity_count()),
                "Most frequent entity mentions (phrase, type, count):",
            ])
            for (phrase, label), count in entities.most_common(15):
                lines.append("  {} [{}]: {}".format(phrase, label, count))
            lines.append("Top 20 trigrams (stop words retained):")
            lines.append(self._format_counts(analyzer.trigram_counts.most_common(self.top_n)))

        rankings = self.author_comparison()
        lines.extend(["", "TRIGRAM AUTHOR COMPARISON", "=" * 27])
        for filename, score in rankings:
            lines.append("Text_4 vs {}: {:.4f}".format(filename, score))
        lines.append(
            "Closest match: {}. Treat this as a stylistic clue, not proof of authorship."
            .format(rankings[0][0])
        )
        lines.append(
            "Subject interpretation: use each text's top content terms and named entities; "
            "the program does not assign a subject automatically."
        )
        return "\n".join(lines)

    @staticmethod
    def _format_counts(pairs):
        if not pairs:
            return "  (no results)"
        return "\n".join("  {}: {}".format(token, count) for token, count in pairs)


def main():
    parser = argparse.ArgumentParser(
        description="Compare four texts with NLTK tokenization, NER, and trigram analysis."
    )
    parser.add_argument(
        "--input-dir", default=".", help="Folder containing Text_1.txt through Text_4.txt"
    )
    parser.add_argument(
        "--top", type=int, default=20, help="Number of frequent tokens and trigrams to show"
    )
    parser.add_argument(
        "--output", default="analysis_report.txt", help="File where the report is saved"
    )
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be at least 1")

    try:
        report = NltkProject(args.input_dir, args.top).run()
        output_path = Path(args.output)
        output_path.write_text(report + "\n", encoding="utf-8")
        print(report)
        print("\nSaved report to {}".format(output_path.resolve()))
    except (FileNotFoundError, ValueError, RuntimeError, LookupError, OSError) as error:
        print("Analysis could not be completed: {}".format(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
