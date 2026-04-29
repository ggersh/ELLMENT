"""ELLMENT — Database models and schema."""
import os
import sqlite3


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source TEXT,
    classification TEXT DEFAULT 'UNCLASSIFIED',
    chunk_count INTEGER DEFAULT 0,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    text TEXT NOT NULL,
    vector_norm REAL,
    FOREIGN KEY (doc_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS queries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    response_id INTEGER
);

CREATE TABLE IF NOT EXISTS responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id INTEGER NOT NULL,
    answer TEXT NOT NULL,
    confidence REAL DEFAULT 0.0,
    latency_ms REAL DEFAULT 0.0,
    model_id TEXT,
    sources TEXT,  -- JSON array of chunk IDs
    reasoning TEXT,  -- explanation of how answer was derived
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (query_id) REFERENCES queries(id)
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    response_id INTEGER NOT NULL,
    relevance_score REAL,
    faithfulness_score REAL,
    completeness_score REAL,
    latency_score REAL,
    overall_score REAL,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (response_id) REFERENCES responses(id)
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    provider TEXT NOT NULL,
    version TEXT,
    parameters TEXT,  -- e.g., "7B", "13B", "70B"
    us_owned INTEGER DEFAULT 1,  -- boolean: US-owned/operated
    open_source INTEGER DEFAULT 1,
    license TEXT,
    swap_memory_gb REAL,
    swap_compute_tflops REAL,
    swap_power_watts REAL,
    swap_weight_kg REAL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS deployment_configs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    platform TEXT NOT NULL,  -- e.g., "E-2D Onboard", "Carrier Server", "Shore SCIF"
    gpu_type TEXT,
    gpu_memory_gb REAL,
    ram_gb REAL,
    storage_gb REAL,
    power_watts REAL,
    weight_kg REAL,
    network_bandwidth_mbps REAL,
    compatible_models TEXT,  -- JSON array of model IDs
    notes TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    stage TEXT NOT NULL,  -- ingest, chunk, vectorize, retrieve, generate, evaluate
    duration_ms REAL,
    items_processed INTEGER DEFAULT 1,
    success INTEGER DEFAULT 1,
    error_message TEXT
);
"""


def get_db(db_path):
    """Get database connection."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path):
    """Initialize database with schema."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.close()


def close_db(conn):
    """Close database connection."""
    if conn:
        conn.close()
