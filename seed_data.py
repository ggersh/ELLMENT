"""ELLMENT — Seed database with demo data."""
import json
import os
from models import get_db, init_db


def seed(db_path):
    """Seed database with demo models, deployment configs, and sample queries."""
    init_db(db_path)
    conn = get_db(db_path)

    # Check if already seeded
    row = conn.execute("SELECT COUNT(*) as c FROM models").fetchone()
    if row['c'] > 0:
        conn.close()
        return

    # ── MODEL REGISTRY ────────────────────────────────────────────────────
    models = [
        ("llama-3-8b", "LLaMA 3 8B", "Meta (US)", "3.0", "8B", 1, 1,
         "Meta Community License", 16.0, 12.0, 150, 0.0,
         "Open-weight model suitable for tactical NLP. Fine-tunable for domain-specific tasks."),
        ("mistral-7b-instruct", "Mistral 7B Instruct", "Mistral AI (FR/US)", "0.3", "7B", 0, 1,
         "Apache 2.0", 14.0, 10.0, 120, 0.0,
         "Strong instruction-following capability. Note: French company — may not meet US-owned requirement."),
        ("phi-3-mini", "Phi-3 Mini", "Microsoft (US)", "3.0", "3.8B", 1, 1,
         "MIT License", 8.0, 6.0, 75, 0.0,
         "Compact model optimized for edge deployment. Excellent SWaP profile for airborne use."),
        ("gpt4-gov", "GPT-4 Government", "OpenAI/Azure Gov (US)", "4.0", "1.7T", 1, 0,
         "Commercial (FedRAMP)", 0.0, 0.0, 0, 0.0,
         "Cloud-hosted. Highest capability but requires network connectivity. FedRAMP High authorized."),
        ("ellment-baseline-v1", "ELLMENT Baseline v1", "Foundry Trace Systems (US)", "1.0", "N/A", 1, 1,
         "Proprietary", 2.0, 1.0, 25, 0.0,
         "Extractive RAG baseline. No neural generation — uses TF-IDF retrieval + template synthesis. Minimal SWaP."),
    ]

    conn.executemany("""
        INSERT INTO models (id, name, provider, version, parameters, us_owned, open_source,
                          license, swap_memory_gb, swap_compute_tflops, swap_power_watts,
                          swap_weight_kg, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, models)

    # ── DEPLOYMENT CONFIGURATIONS ─────────────────────────────────────────
    configs = [
        ("deploy-e2d-onboard", "E-2D Onboard (Mission Computer)", "E-2D Airborne",
         "Integrated GPU", 8.0, 32.0, 256.0, 200, 5.0, 10.0,
         json.dumps(["phi-3-mini", "ellment-baseline-v1"]),
         "Constrained SWaP. Must operate at altitude with vibration and thermal limits."),
        ("deploy-carrier-server", "Carrier Strike Group Server", "CVN Shipboard",
         "NVIDIA A30", 24.0, 128.0, 2000.0, 800, 25.0, 1000.0,
         json.dumps(["llama-3-8b", "phi-3-mini", "ellment-baseline-v1"]),
         "Ship's server room. Good compute but no external connectivity in EMCON."),
        ("deploy-shore-scif", "Shore-Based SCIF", "Shore Facility",
         "NVIDIA A100", 80.0, 512.0, 10000.0, 1500, 50.0, 10000.0,
         json.dumps(["llama-3-8b", "mistral-7b-instruct", "phi-3-mini", "gpt4-gov", "ellment-baseline-v1"]),
         "Full compute capability. Network access for cloud models. Pre-deployment training environment."),
        ("deploy-portable-kit", "Tactical Portable Kit", "Expeditionary",
         "NVIDIA Jetson Orin", 16.0, 64.0, 512.0, 60, 3.0, 100.0,
         json.dumps(["phi-3-mini", "ellment-baseline-v1"]),
         "Ruggedized portable case. Battery-operable for 4 hours. Suitable for COC deployment."),
    ]

    conn.executemany("""
        INSERT INTO deployment_configs (id, name, platform, gpu_type, gpu_memory_gb,
                                       ram_gb, storage_gb, power_watts, weight_kg,
                                       network_bandwidth_mbps, compatible_models, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, configs)

    # ── INGEST CORPUS DOCUMENTS INTO DB ───────────────────────────────────
    corpus_dir = os.path.join(os.path.dirname(db_path), '..', 'corpus')
    corpus_dir = os.path.abspath(corpus_dir)
    for filename in os.listdir(corpus_dir):
        if filename.endswith('.json'):
            with open(os.path.join(corpus_dir, filename)) as f:
                docs_data = json.load(f)
            for doc in docs_data:
                conn.execute("""
                    INSERT OR IGNORE INTO documents (id, title, source, classification, chunk_count)
                    VALUES (?, ?, ?, ?, ?)
                """, (doc['id'], doc['title'], doc.get('source', ''),
                      doc.get('classification', 'UNCLASSIFIED'), len(doc.get('chunks', []))))
                for chunk in doc.get('chunks', []):
                    conn.execute("""
                        INSERT OR IGNORE INTO chunks (id, doc_id, text)
                        VALUES (?, ?, ?)
                    """, (chunk['id'], doc['id'], chunk['text']))

    # ── SAMPLE QUERIES & RESPONSES (pre-computed for demo) ────────────────
    sample_queries = [
        "What is the E-2D's primary role in carrier strike group operations?",
        "How does the Mission Commander prioritize threats?",
        "What are the procedures during degraded communications?",
        "Explain Cooperative Engagement Capability and its benefits.",
        "What are the crew resource management concerns for the E-2D?",
    ]

    for q_text in sample_queries:
        conn.execute("INSERT INTO queries (text) VALUES (?)", (q_text,))

    conn.commit()
    conn.close()
