"""ELLMENT — Corpus loader, chunker, and TF-IDF vectorizer."""
import json
import os
import math
from collections import Counter


class Document:
    """Represents an ingested document with its chunks."""
    def __init__(self, id, title, source, classification, chunks):
        self.id = id
        self.title = title
        self.source = source
        self.classification = classification
        self.chunks = chunks


class Chunk:
    """A text chunk with metadata."""
    def __init__(self, id, doc_id, text, doc_title="", doc_source=""):
        self.id = id
        self.doc_id = doc_id
        self.text = text
        self.doc_title = doc_title
        self.doc_source = doc_source
        self.vector = None


class TFIDFVectorizer:
    """Simple TF-IDF vectorizer (no sklearn dependency for lightweight deploy)."""

    def __init__(self):
        self.vocabulary = {}
        self.idf = {}
        self.fitted = False

    def _tokenize(self, text):
        """Basic tokenization: lowercase, split on non-alpha, remove stopwords."""
        import re
        tokens = re.findall(r'[a-z0-9]+', text.lower())
        stopwords = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                     'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                     'would', 'could', 'should', 'may', 'might', 'shall', 'can',
                     'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                     'as', 'into', 'through', 'during', 'before', 'after', 'and',
                     'but', 'or', 'nor', 'not', 'so', 'yet', 'both', 'either',
                     'neither', 'each', 'every', 'all', 'any', 'few', 'more',
                     'most', 'other', 'some', 'such', 'no', 'only', 'own', 'same',
                     'than', 'too', 'very', 'just', 'that', 'this', 'these', 'those',
                     'it', 'its', 'they', 'them', 'their', 'we', 'our', 'he', 'she',
                     'his', 'her', 'which', 'who', 'whom', 'what', 'when', 'where'}
        return [t for t in tokens if t not in stopwords and len(t) > 1]

    def fit(self, texts):
        """Build vocabulary and compute IDF from corpus."""
        n_docs = len(texts)
        doc_freq = Counter()
        vocab_set = set()

        for text in texts:
            tokens = set(self._tokenize(text))
            for token in tokens:
                doc_freq[token] += 1
                vocab_set.add(token)

        self.vocabulary = {word: idx for idx, word in enumerate(sorted(vocab_set))}
        self.idf = {}
        for word, freq in doc_freq.items():
            self.idf[word] = math.log((n_docs + 1) / (freq + 1)) + 1

        self.fitted = True

    def transform(self, text):
        """Transform a single text into a TF-IDF vector."""
        if not self.fitted:
            raise RuntimeError("Vectorizer not fitted. Call fit() first.")

        tokens = self._tokenize(text)
        tf = Counter(tokens)
        total = len(tokens) if tokens else 1

        vector = {}
        for word, count in tf.items():
            if word in self.vocabulary:
                tf_val = count / total
                idf_val = self.idf.get(word, 1.0)
                vector[self.vocabulary[word]] = tf_val * idf_val

        return vector

    def transform_batch(self, texts):
        """Transform multiple texts."""
        return [self.transform(t) for t in texts]


def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two sparse vectors (dicts)."""
    if not vec_a or not vec_b:
        return 0.0

    dot = sum(vec_a.get(k, 0) * vec_b.get(k, 0) for k in set(vec_a) & set(vec_b))
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class CorpusManager:
    """Manages document corpus ingestion and vectorization."""

    def __init__(self, corpus_dir):
        self.corpus_dir = corpus_dir
        self.documents = []
        self.chunks = []
        self.vectorizer = TFIDFVectorizer()
        self._chunk_vectors = []

    def load_corpus(self):
        """Load all JSON corpus files from the corpus directory."""
        self.documents = []
        self.chunks = []

        for filename in os.listdir(self.corpus_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.corpus_dir, filename)
                with open(filepath, 'r') as f:
                    docs_data = json.load(f)

                for doc_data in docs_data:
                    doc = Document(
                        id=doc_data['id'],
                        title=doc_data['title'],
                        source=doc_data.get('source', 'Unknown'),
                        classification=doc_data.get('classification', 'UNCLASSIFIED'),
                        chunks=[]
                    )
                    for chunk_data in doc_data.get('chunks', []):
                        chunk = Chunk(
                            id=chunk_data['id'],
                            doc_id=doc_data['id'],
                            text=chunk_data['text'],
                            doc_title=doc_data['title'],
                            doc_source=doc_data.get('source', 'Unknown')
                        )
                        doc.chunks.append(chunk)
                        self.chunks.append(chunk)
                    self.documents.append(doc)

        # Fit vectorizer on all chunk texts
        if self.chunks:
            texts = [c.text for c in self.chunks]
            self.vectorizer.fit(texts)
            self._chunk_vectors = self.vectorizer.transform_batch(texts)
            for i, chunk in enumerate(self.chunks):
                chunk.vector = self._chunk_vectors[i]

        return len(self.documents), len(self.chunks)

    def get_stats(self):
        """Return corpus statistics."""
        return {
            "total_documents": len(self.documents),
            "total_chunks": len(self.chunks),
            "vocabulary_size": len(self.vectorizer.vocabulary) if self.vectorizer.fitted else 0,
            "sources": list(set(d.source for d in self.documents))
        }
