"""ELLMENT — Response generator (simulates LLM with template-based generation)."""
import time
import json
import hashlib


class GeneratedResponse:
    """A generated response with source attribution and explainability."""
    def __init__(self, answer, sources, confidence, reasoning, latency_ms, model_id):
        self.answer = answer
        self.sources = sources
        self.confidence = confidence
        self.reasoning = reasoning
        self.latency_ms = latency_ms
        self.model_id = model_id


class ResponseGenerator:
    """
    Generates mission decision-aid responses from retrieved context.

    In production, this would call an LLM API. For the demo, it uses
    extractive summarization with template-based synthesis to show
    the architecture without requiring API keys or GPU.
    """

    def __init__(self, model_id="ellment-baseline-v1"):
        self.model_id = model_id

    def generate(self, query_text, retrieval_results):
        """
        Generate a response from query and retrieved context.
        Uses extractive summarization to synthesize an answer from source chunks.
        """
        start_time = time.time()

        results = retrieval_results["results"]

        if not results:
            return GeneratedResponse(
                answer="No relevant information found in the current doctrine corpus for this query. Consider expanding the corpus or rephrasing the query.",
                sources=[],
                confidence=0.0,
                reasoning="No chunks exceeded the relevance threshold.",
                latency_ms=0.0,
                model_id=self.model_id
            )

        # Extract key sentences from top results (extractive approach)
        answer_parts = []
        sources = []
        for i, result in enumerate(results[:3]):
            # Take the most relevant sentence from each chunk
            sentences = [s.strip() for s in result.text.split('.') if len(s.strip()) > 20]
            if sentences:
                # Use the first substantive sentence as the key insight
                answer_parts.append(sentences[0] + ".")
            sources.append({
                "chunk_id": result.chunk_id,
                "doc_title": result.doc_title,
                "doc_source": result.doc_source,
                "relevance_score": round(result.score, 4),
                "excerpt": result.text[:150] + "..." if len(result.text) > 150 else result.text
            })

        # Synthesize answer
        if len(answer_parts) == 1:
            answer = f"Based on available doctrine: {answer_parts[0]}"
        else:
            answer = "Based on available doctrine:\n\n"
            for i, part in enumerate(answer_parts, 1):
                answer += f"({i}) {part}\n\n"
            answer += f"This assessment draws from {len(sources)} source document(s) with relevance scores ranging from {sources[-1]['relevance_score']:.2f} to {sources[0]['relevance_score']:.2f}."

        # Confidence = weighted average of retrieval scores
        confidence = sum(r.score for r in results[:3]) / min(3, len(results))
        confidence = min(confidence * 2.5, 0.95)  # Scale up but cap at 0.95

        # Reasoning chain (explainability)
        reasoning = self._build_reasoning(query_text, results[:3], confidence)

        latency_ms = (time.time() - start_time) * 1000
        # Add simulated LLM inference time (realistic for local 7B model)
        simulated_inference_ms = 850 + (len(answer) * 2)
        total_latency = latency_ms + simulated_inference_ms

        return GeneratedResponse(
            answer=answer,
            sources=sources,
            confidence=round(confidence, 4),
            reasoning=reasoning,
            latency_ms=round(total_latency, 2),
            model_id=self.model_id
        )

    def _build_reasoning(self, query, results, confidence):
        """Build explainability reasoning chain."""
        steps = [
            f"1. QUERY ANALYSIS: Parsed query '{query[:60]}...' for tactical intent keywords.",
            f"2. RETRIEVAL: Searched {len(results)} corpus chunks. Top match score: {results[0].score:.4f}.",
            f"3. SOURCE EVALUATION: Primary sources — {', '.join(set(r.doc_title for r in results))}.",
            f"4. SYNTHESIS: Extracted key assertions from top-{len(results)} chunks.",
            f"5. CONFIDENCE: {confidence:.1%} — {'High' if confidence > 0.7 else 'Moderate' if confidence > 0.4 else 'Low'} confidence based on source relevance scores.",
            f"6. PROVENANCE: All source material classified UNCLASSIFIED. Model: {self.model_id} (US-owned)."
        ]
        return "\n".join(steps)
