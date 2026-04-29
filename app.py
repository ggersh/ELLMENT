"""
ELLMENT — E-2D Large Language Model Entity
LLMOps platform for mission decision-aid tools.
"""
import json
import time
from flask import Flask, render_template, request, jsonify
from config import Config
from models import get_db, init_db, close_db
from seed_data import seed
from corpus_engine import CorpusManager
from retriever import Retriever
from generator import ResponseGenerator
from evaluator import Evaluator

app = Flask(__name__)
app.config.from_object(Config)

# Initialize database and seed
with app.app_context():
    init_db(app.config["DATABASE"])
    seed(app.config["DATABASE"])

# Initialize RAG pipeline
corpus_mgr = CorpusManager(app.config["CORPUS_DIR"])
corpus_mgr.load_corpus()
retriever = Retriever(corpus_mgr)
generator = ResponseGenerator()
evaluator = Evaluator()


def db():
    """Get database connection for current request."""
    return get_db(app.config["DATABASE"])


# ── PAGE ROUTES ───────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    """Pipeline overview dashboard."""
    conn = db()
    stats = {
        "documents": conn.execute("SELECT COUNT(*) as c FROM documents").fetchone()["c"],
        "chunks": conn.execute("SELECT COUNT(*) as c FROM chunks").fetchone()["c"],
        "queries": conn.execute("SELECT COUNT(*) as c FROM queries").fetchone()["c"],
        "responses": conn.execute("SELECT COUNT(*) as c FROM responses").fetchone()["c"],
        "models": conn.execute("SELECT COUNT(*) as c FROM models").fetchone()["c"],
    }
    corpus_stats = corpus_mgr.get_stats()
    recent_metrics = conn.execute(
        "SELECT * FROM pipeline_metrics ORDER BY timestamp DESC LIMIT 10"
    ).fetchall()
    conn.close()
    return render_template("dashboard.html", stats=stats, corpus_stats=corpus_stats,
                           recent_metrics=recent_metrics)


@app.route("/ask")
def ask_page():
    """Operator-facing mission assistant — clean query interface for pilots/crew."""
    return render_template("ask.html")


@app.route("/query")
def query_page():
    """Mission decision aid — NLP query interface (developer view)."""
    conn = db()
    recent_queries = conn.execute(
        "SELECT q.*, r.answer, r.confidence FROM queries q "
        "LEFT JOIN responses r ON r.query_id = q.id "
        "ORDER BY q.timestamp DESC LIMIT 10"
    ).fetchall()
    conn.close()
    return render_template("query.html", recent_queries=recent_queries)


@app.route("/corpus")
def corpus_page():
    """Document corpus management."""
    conn = db()
    documents = conn.execute("SELECT * FROM documents ORDER BY ingested_at DESC").fetchall()
    conn.close()
    return render_template("corpus.html", documents=documents, stats=corpus_mgr.get_stats())


@app.route("/evaluate")
def evaluate_page():
    """Evaluation metrics dashboard."""
    conn = db()
    evaluations = conn.execute("""
        SELECT e.*, r.answer, q.text as query_text
        FROM evaluations e
        JOIN responses r ON e.response_id = r.id
        JOIN queries q ON r.query_id = q.id
        ORDER BY e.evaluated_at DESC LIMIT 20
    """).fetchall()
    # Aggregate metrics
    agg = conn.execute("""
        SELECT AVG(relevance_score) as avg_relevance,
               AVG(faithfulness_score) as avg_faithfulness,
               AVG(completeness_score) as avg_completeness,
               AVG(latency_score) as avg_latency,
               AVG(overall_score) as avg_overall,
               COUNT(*) as total
        FROM evaluations
    """).fetchone()
    conn.close()
    return render_template("evaluate.html", evaluations=evaluations, aggregate=agg)


@app.route("/models")
def models_page():
    """Model registry and provenance tracking."""
    conn = db()
    models = conn.execute("SELECT * FROM models ORDER BY us_owned DESC, parameters").fetchall()
    conn.close()
    return render_template("models.html", models=models)


@app.route("/deploy")
def deploy_page():
    """SWaP deployment planner."""
    conn = db()
    configs = conn.execute("SELECT * FROM deployment_configs").fetchall()
    models = conn.execute("SELECT * FROM models").fetchall()
    conn.close()
    return render_template("deploy.html", configs=configs, models=models)


@app.route("/about")
def about_page():
    """ELLMENT overview and Phase I scope."""
    return render_template("about.html")


# ── API ROUTES ────────────────────────────────────────────────────────────────

@app.route("/api/query", methods=["POST"])
def api_query():
    """Process a natural language query through the RAG pipeline."""
    data = request.get_json()
    query_text = data.get("query", "").strip()
    if not query_text:
        return jsonify({"error": "Query text is required"}), 400

    pipeline_start = time.time()

    # Step 1: Retrieve
    retrieval = retriever.retrieve_with_context(query_text, top_k=5)

    # Step 2: Generate
    response = generator.generate(query_text, retrieval)

    # Step 3: Evaluate
    evaluation = evaluator.evaluate(query_text, response, retrieval)

    total_latency = (time.time() - pipeline_start) * 1000

    # Store in database
    conn = db()
    cur = conn.execute("INSERT INTO queries (text) VALUES (?)", (query_text,))
    query_id = cur.lastrowid

    cur = conn.execute("""
        INSERT INTO responses (query_id, answer, confidence, latency_ms, model_id, sources, reasoning)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (query_id, response.answer, response.confidence, response.latency_ms,
          response.model_id, json.dumps(response.sources), response.reasoning))
    response_id = cur.lastrowid

    conn.execute("""
        INSERT INTO evaluations (response_id, relevance_score, faithfulness_score,
                                completeness_score, latency_score, overall_score)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (response_id, evaluation.relevance_score, evaluation.faithfulness_score,
          evaluation.completeness_score, evaluation.latency_score, evaluation.overall_score))

    # Log pipeline metrics
    conn.execute("""
        INSERT INTO pipeline_metrics (stage, duration_ms, items_processed, success)
        VALUES ('full_pipeline', ?, 1, 1)
    """, (total_latency,))

    conn.commit()
    conn.close()

    return jsonify({
        "query_id": query_id,
        "answer": response.answer,
        "confidence": response.confidence,
        "sources": response.sources,
        "reasoning": response.reasoning,
        "evaluation": {
            "relevance": evaluation.relevance_score,
            "faithfulness": evaluation.faithfulness_score,
            "completeness": evaluation.completeness_score,
            "latency": evaluation.latency_score,
            "overall": evaluation.overall_score
        },
        "latency_ms": round(total_latency, 2),
        "model_id": response.model_id
    })


@app.route("/api/corpus/stats")
def api_corpus_stats():
    """Return corpus statistics."""
    return jsonify(corpus_mgr.get_stats())


@app.route("/api/corpus/chunks/<doc_id>")
def api_corpus_chunks(doc_id):
    """Return chunks for a specific document."""
    chunks = [{"id": c.id, "text": c.text}
              for c in corpus_mgr.chunks if c.doc_id == doc_id]
    return jsonify({"doc_id": doc_id, "chunks": chunks})


@app.route("/api/models")
def api_models():
    """Return model registry."""
    conn = db()
    models = conn.execute("SELECT * FROM models").fetchall()
    conn.close()
    return jsonify([dict(m) for m in models])


@app.route("/api/metrics")
def api_metrics():
    """Return pipeline performance metrics."""
    conn = db()
    metrics = conn.execute("""
        SELECT stage, AVG(duration_ms) as avg_ms, COUNT(*) as count,
               SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as successes
        FROM pipeline_metrics
        GROUP BY stage
    """).fetchall()
    conn.close()
    return jsonify([dict(m) for m in metrics])


@app.route("/api/evaluations/summary")
def api_evaluations_summary():
    """Return evaluation summary metrics."""
    conn = db()
    summary = conn.execute("""
        SELECT AVG(relevance_score) as avg_relevance,
               AVG(faithfulness_score) as avg_faithfulness,
               AVG(completeness_score) as avg_completeness,
               AVG(latency_score) as avg_latency,
               AVG(overall_score) as avg_overall,
               COUNT(*) as total_evaluations
        FROM evaluations
    """).fetchone()
    conn.close()
    return jsonify(dict(summary) if summary else {})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
