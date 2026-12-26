# Project Prometheus

A research prototype for exploring relationships in scientific literature using an AI agent, PubMed, and a persistent Neo4j knowledge graph.

## What it does

Given a research question, the prototype is designed to:

1. Query the existing knowledge graph for connections between scientific concepts.
2. Retrieve relevant abstracts from PubMed.
3. Extract entity–relationship–entity triplets using an LLM and write them to Neo4j.
4. Synthesize a response using retrieved literature and previously stored relationships.

The Streamlit interface displays tool calls and observations during the workflow.

## Research direction

The prototype raises questions about the reliability of automatically extracted relationships. Future work could retain explicit source provenance for each relationship, compare graph-only repair with evidence-grounded repair, and measure incorrect additions or corrections against controlled graph inconsistencies.

This is an exploratory implementation, not a validated scientific or clinical decision-support system. Extracted relationships and generated answers may be incorrect and should be checked against primary evidence.

## Architecture

- **Python / Streamlit** — interactive application
- **LangChain / Groq** — tool-using language-model agent
- **PubMed E-utilities** — scientific literature retrieval
- **Neo4j** — persistent knowledge graph

## Local setup

Use Python 3.11+ and a running Neo4j database. Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Set these environment variables before running the app:

| Variable | Required | Description |
| --- | --- | --- |
| `NEO4J_URI` | No | Defaults to `neo4j://localhost:7687` |
| `NEO4J_USERNAME` | No | Defaults to `neo4j` |
| `NEO4J_PASSWORD` | Yes | Database password |
| `PUBMED_API_KEY` | No | Optional NCBI API key |

For example, in Bash, set `NEO4J_PASSWORD` in your shell session using a secret you have configured in Neo4j. Do not commit credentials. Then run:

```bash
streamlit run app.py
```

Enter your Groq API key in the application's password field.

## Status

Independent undergraduate research prototype. No formal benchmark, clinical validation, or claim of novel scientific discovery is made.
