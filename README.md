# ELLMENT — E-2D Large Language Model Entity

**LLMOps Platform for Mission Decision-Aid Tools**

SBIR Topic: DON26BZ01-NV010 | Phase I Architecture Demonstration

---

## Overview

ELLMENT is a foundational LLMOps architecture for deploying Large Language Models as real-time mission decision-aid tools for the E-2D Advanced Hawkeye platform. The system enables crew members to query tactical doctrine, operational procedures, and threat information using natural language — with full source attribution, explainability, and quality evaluation.

## Key Capabilities

- **RAG Pipeline** — Retrieval-Augmented Generation over tactical doctrine corpus
- **Explainability** — Full reasoning chain and source attribution for every response
- **Evaluation Framework** — Automated relevance, faithfulness, completeness metrics
- **Model Registry** — US provenance tracking and compliance verification
- **SWaP Planning** — Deployment analysis for airborne, shipboard, and shore environments
- **Offline Operation** — No cloud API dependencies; air-gapped/EMCON capable

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the application (port 5001)
python app.py

# Open browser to http://localhost:5001
```

The application auto-initializes the database and loads the surrogate doctrine corpus on first run.

## Architecture

```
User Query → Query Analysis → Vector Retrieval → Response Generation → Source Attribution → Decision Aid
                                    ↕                      ↕
                              Doctrine Corpus         Model Registry
                                    ↕                      ↕
                              TF-IDF Index           Evaluation Engine
```

## Project Structure

```
ELLMENT/
├── app.py              # Flask application (7 pages + 5 API endpoints)
├── corpus_engine.py    # Document loader, chunker, TF-IDF vectorizer
├── retriever.py        # Cosine similarity retrieval engine
├── generator.py        # Response generation with source attribution
├── evaluator.py        # Automated quality metrics
├── models.py           # Database schema (8 tables)
├── seed_data.py        # Demo data (models, configs, sample corpus)
├── config.py           # Application configuration
├── corpus/             # Surrogate Navy doctrine documents (JSON)
├── templates/          # HTML templates (military dark theme)
└── static/css/         # Stylesheet
```

## Demo Pages

| Page | Description |
|------|-------------|
| **Pipeline** | LLMOps architecture dashboard with live system stats |
| **Query** | Natural language query interface with real-time RAG |
| **Corpus** | Document management and chunk viewer |
| **Evaluate** | Quality metrics dashboard (relevance, faithfulness, completeness) |
| **Models** | Model registry with US provenance compliance |
| **Deploy** | SWaP analysis for airborne/shipboard/shore deployment |
| **About** | Program overview and Phase I objectives |

## Technical Approach

### Phase I (Current)
- Define LLMOps architecture for tactical NLP
- Demonstrate baseline RAG over unclassified surrogate doctrine
- Evaluate model candidates (LLaMA 3, Phi-3, etc.) for US provenance
- Assess SWaP feasibility across deployment platforms
- Establish automated evaluation metrics framework

### Phase II (Planned)
- Integrate classified doctrine and mission data
- Deploy fine-tuned 8B-parameter model on carrier server
- Implement multi-modal data ingestion
- User testing with Navy SMEs

### Phase III (Vision)
- Airborne-optimized compact model on E-2D mission computer
- Real-time tactical decision support without connectivity
- Integration with CEC and Link-16 data feeds

## Security & Compliance

- **US-Owned & Operated** — No foreign influence on model or data
- **Air-gapped capable** — Full offline operation
- **Model transparency** — Complete explainability of all outputs
- **Audit logging** — Full pipeline activity tracking
- **Information Assurance** — Designed for DoD IA policy compliance

## Classification

**UNCLASSIFIED // FOR DEMONSTRATION ONLY**

All corpus data consists of unclassified surrogate materials derived from publicly available sources.

---

*Foundry Trace Systems LLC*
