"""ELLMENT — Retrieval engine for RAG pipeline."""
import time
from corpus_engine import cosine_similarity


class RetrievalResult:
    """A single retrieval result with score and metadata."""
    def __init__(self, chunk, score):
        self.chunk = chunk
        self.score = score
        self.chunk_id = chunk.id
        self.doc_id = chunk.doc_id
        self.doc_title = chunk.doc_title
        self.doc_source = chunk.doc_source
        self.text = chunk.text


class Retriever:
    """Retrieves relevant chunks from corpus using cosine similarity."""

    def __init__(self, corpus_manager):
        self.corpus = corpus_manager

    def retrieve(self, query_text, top_k=5, threshold=0.05):
        """
        Retrieve top-k most relevant chunks for a query.
        Returns list of RetrievalResult objects sorted by descending score.
        """
        start_time = time.time()

        query_vector = self.corpus.vectorizer.transform(query_text)

        results = []
        for chunk in self.corpus.chunks:
            if chunk.vector:
                score = cosine_similarity(query_vector, chunk.vector)
                if score >= threshold:
                    results.append(RetrievalResult(chunk, score))

        results.sort(key=lambda r: r.score, reverse=True)
        results = results[:top_k]

        latency_ms = (time.time() - start_time) * 1000

        return results, latency_ms

    def retrieve_with_context(self, query_text, top_k=5):
        """Retrieve results with additional context metadata."""
        results, latency_ms = self.retrieve(query_text, top_k)

        return {
            "results": results,
            "query": query_text,
            "top_k": top_k,
            "num_results": len(results),
            "latency_ms": round(latency_ms, 2),
            "max_score": round(results[0].score, 4) if results else 0.0,
            "sources_used": list(set(r.doc_title for r in results))
        }
