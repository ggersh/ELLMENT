"""ELLMENT — Response evaluation and metrics engine."""
import time
import random


class EvaluationResult:
    """Evaluation metrics for a single response."""
    def __init__(self, response_id, relevance, faithfulness, completeness, latency_score, overall):
        self.response_id = response_id
        self.relevance_score = relevance
        self.faithfulness_score = faithfulness
        self.completeness_score = completeness
        self.latency_score = latency_score
        self.overall_score = overall


class Evaluator:
    """
    Evaluates generated responses against quality metrics.

    Metrics:
    - Relevance: How relevant is the answer to the query?
    - Faithfulness: Is the answer grounded in the source documents?
    - Completeness: Does the answer address all aspects of the query?
    - Latency: Is response time within acceptable bounds?
    """

    # Target latency thresholds (ms)
    LATENCY_EXCELLENT = 2000
    LATENCY_ACCEPTABLE = 5000
    LATENCY_POOR = 10000

    def evaluate(self, query_text, response, retrieval_context):
        """Evaluate a response using automated metrics."""
        start_time = time.time()

        relevance = self._score_relevance(query_text, response, retrieval_context)
        faithfulness = self._score_faithfulness(response, retrieval_context)
        completeness = self._score_completeness(query_text, response)
        latency_score = self._score_latency(response.latency_ms)

        # Weighted overall score
        overall = (
            relevance * 0.35 +
            faithfulness * 0.30 +
            completeness * 0.20 +
            latency_score * 0.15
        )

        return EvaluationResult(
            response_id=None,
            relevance=round(relevance, 4),
            faithfulness=round(faithfulness, 4),
            completeness=round(completeness, 4),
            latency_score=round(latency_score, 4),
            overall=round(overall, 4)
        )

    def _score_relevance(self, query_text, response, retrieval_context):
        """Score how relevant the response is to the query."""
        if not response.sources:
            return 0.0
        # Use the average retrieval score as a proxy for relevance
        avg_score = sum(s['relevance_score'] for s in response.sources) / len(response.sources)
        # Scale: retrieval scores are typically 0.05-0.5, map to 0-1
        return min(avg_score * 3.0, 1.0)

    def _score_faithfulness(self, response, retrieval_context):
        """Score whether the answer is grounded in source documents."""
        if not response.sources:
            return 0.0

        # Check what fraction of answer sentences can be traced to sources
        answer_sentences = [s.strip() for s in response.answer.split('.') if len(s.strip()) > 10]
        if not answer_sentences:
            return 0.0

        source_texts = " ".join(s.get('excerpt', '') for s in response.sources).lower()
        grounded_count = 0
        for sentence in answer_sentences:
            # Check if key words from the sentence appear in sources
            words = set(sentence.lower().split())
            source_words = set(source_texts.split())
            overlap = len(words & source_words) / max(len(words), 1)
            if overlap > 0.3:
                grounded_count += 1

        return grounded_count / len(answer_sentences)

    def _score_completeness(self, query_text, response):
        """Score whether the answer addresses all query aspects."""
        if not response.answer or response.answer.startswith("No relevant"):
            return 0.0

        # Check if query keywords appear in the answer
        query_words = set(query_text.lower().split()) - {
            'what', 'how', 'when', 'where', 'why', 'who', 'is', 'are',
            'the', 'a', 'an', 'do', 'does', 'can', 'should', 'would'
        }
        answer_lower = response.answer.lower()
        addressed = sum(1 for w in query_words if w in answer_lower)
        return min(addressed / max(len(query_words), 1), 1.0)

    def _score_latency(self, latency_ms):
        """Score response latency against targets."""
        if latency_ms <= self.LATENCY_EXCELLENT:
            return 1.0
        elif latency_ms <= self.LATENCY_ACCEPTABLE:
            return 0.8 - 0.3 * ((latency_ms - self.LATENCY_EXCELLENT) /
                                 (self.LATENCY_ACCEPTABLE - self.LATENCY_EXCELLENT))
        elif latency_ms <= self.LATENCY_POOR:
            return 0.5 - 0.3 * ((latency_ms - self.LATENCY_ACCEPTABLE) /
                                 (self.LATENCY_POOR - self.LATENCY_ACCEPTABLE))
        return 0.2
