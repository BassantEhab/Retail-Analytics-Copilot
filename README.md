# Retail Analytics Copilot (DSPy + LangGraph)

Local AI agent for retail analytics using hybrid RAG+SQL approach. Built with DSPy and LangGraph, powered by Phi-3.5-mini via Ollama.

## Graph Design

Router → Retriever → Planner → NL→SQL → Executor → Synthesizer → Repair Loop → Checkpointer

- Conditional routing: RAG-only queries skip SQL nodes; SQL failures trigger repair (max 2 retries)
- Hybrid approach combines TF-IDF document retrieval with SQLite query execution

## DSPy Impact

- **Router Module**: Enhanced query classification with explicit distinctions between SQL-only vs hybrid queries, reducing unnecessary document retrieval overhead
- **NL→SQL Generation**: 4 hand-crafted SQL examples targeting specific patterns; replaced BETWEEN with `>= AND <=` to fix tokenization issues
- **NO_DATA_FOUND Handling**: Explicit detection and communication of empty query results prevents hallucination when database returns 0 rows
- **Schema Optimization**: Reduced context to ~200 tokens to improve accuracy on resource-constrained Phi-3.5-mini

## Key Assumptions

- **CostOfGoods**: 70% of UnitPrice (Northwind lacks cost data)
- **Repair Strategy**: Max 2 retries per question; -20% confidence penalty per retry
- **Model**: Phi-3.5-mini (5-30s per query, 300s timeout)

## Setup

```bash
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
ollama serve

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

## 6 Evaluation Questions

1. RAG-only: Return policy for beverages
2. Hybrid: Top category during Summer Beverages 1997
3. Hybrid: AOV during Winter Classics 1997
4. SQL-only: Top 3 products by revenue all-time
5. Hybrid: Revenue from Beverages during Summer 1997
6. Hybrid: Top customer by gross margin in 1997
