"""LangGraph-based hybrid RAG+SQL agent for retail analytics."""
import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

from langgraph.graph import StateGraph, END
import dspy

from agent.rag import TFIDFRetriever
from agent.tools import SQLiteDB
from agent.dspy_signatures import Router, NLToSQLModule, SynthesizerModule



class GraphState(TypedDict):
    """State passed through the graph nodes."""
    question: str
    format_hint: str
    route: str  # rag | sql | hybrid
    retrieved_docs: List[Dict[str, Any]]  # [{id, content, source, score}, ...]
    constraints: Dict[str, Any]  # {dates, kpis, categories}
    sql: str  # generated SQL query
    sql_results: List[Dict[str, Any]]  # query results
    sql_error: str  # error message if SQL failed
    final_answer: str  # synthesized answer
    explanation: str  # reasoning
    citations: List[str]  # source IDs and table names
    confidence: float
    repair_count: int  # tracks retry attempts
    should_repair: bool  # flag for conditional edge
    trace: List[Dict[str, Any]]  # execution log


def route_query(state: GraphState, router: Router) -> GraphState:
    """Node 1: Classify query as rag, sql, or hybrid."""
    question = state["question"]

    result = router(question)
    route = result.route.lower().strip()

    state["route"] = route

    state["trace"].append({
        "node": "router",
        "input": question,
        "output": route,
        "timestamp": datetime.now().isoformat()
    })

    return state


def retrieve_docs(
    state: GraphState,
    retriever: TFIDFRetriever
) -> GraphState:
    """Node 2: Retrieve relevant document chunks via TF-IDF."""
    question = state["question"]


    results = retriever.retrieve(question, top_k=2)

    state["retrieved_docs"] = results

    state["trace"].append({
        "node": "retriever",
        "input": question,
        "num_results": len(results),
        "sources": [r["id"] for r in results],
        "scores": [r["score"] for r in results],
        "timestamp": datetime.now().isoformat()
    })

    return state


def extract_constraints(state: GraphState) -> GraphState:
    """Node 3: Extract constraints from docs (dates, KPIs, categories)."""
    docs_text = "\n".join([d["content"] for d in state["retrieved_docs"]])
    question = state["question"]

    constraints = {
        "dates": [],
        "kpis": [],
        "categories": []
    }

    # Simple pattern matching for dates (YYYY-MM-DD)
    date_pattern = r"\d{4}-\d{2}-\d{2}"
    constraints["dates"] = re.findall(date_pattern, docs_text)

    # Simple pattern matching for KPIs
    kpi_keywords = ["AOV", "Revenue", "Margin", "CLV", "Quantity"]
    constraints["kpis"] = [kpi for kpi in kpi_keywords if kpi.lower() in docs_text.lower()]

    # Simple pattern matching for categories
    category_keywords = [
        "Beverages", "Condiments", "Confections", "Dairy", "Grains",
        "Meat", "Produce", "Seafood"
    ]
    constraints["categories"] = [
        cat for cat in category_keywords if cat.lower() in docs_text.lower()
    ]

    state["constraints"] = constraints
    state["trace"].append({
        "node": "planner",
        "extracted_constraints": constraints,
        "timestamp": datetime.now().isoformat()
    })

    return state


def generate_sql(
    state: GraphState,
    nl_to_sql: NLToSQLModule,
    db: SQLiteDB
) -> GraphState:
    """Node 4: Generate SQL from natural language."""
    question = state["question"]
    db_schema = db.get_slim_schema_description()


    doc_context = "\n".join([
        f"[{d['id']}] {d['content'][:200]}..."
        for d in state["retrieved_docs"]
    ])
    result = nl_to_sql(
        question=question,
        db_schema=db_schema,
        retrieved_docs=doc_context
    )

    state["sql"] = result.sql

    state["trace"].append({
        "node": "nl_to_sql",
        "input": question,
        "output_sql": result.sql,
        "timestamp": datetime.now().isoformat()
    })

    return state


def execute_sql(state: GraphState, db: SQLiteDB) -> GraphState:
    """Node 5: Execute SQL query and capture results."""
    sql = state["sql"]

    if not sql or not sql.strip():
        state["sql_error"] = "No SQL query generated"
        state["sql_results"] = []
        state["trace"].append({
            "node": "executor",
            "status": "error",
            "error": "No SQL query",
            "timestamp": datetime.now().isoformat()
        })
        return state

    success, results, error = db.execute_query(sql)

    if success:
        state["sql_results"] = results
        state["sql_error"] = ""
        state["trace"].append({
            "node": "executor",
            "status": "success",
            "num_rows": len(results),
            "sql": sql,
            "timestamp": datetime.now().isoformat()
        })
    else:
        state["sql_error"] = error
        state["sql_results"] = []
        state["trace"].append({
            "node": "executor",
            "status": "error",
            "error": error,
            "sql": sql,
            "timestamp": datetime.now().isoformat()
        })

    return state


def synthesize_answer(
    state: GraphState,
    synthesizer: SynthesizerModule
) -> GraphState:
    """Node 6: Synthesize final answer with citations."""
    question = state["question"]
    format_hint = state["format_hint"]


    doc_context = "\n".join([
        f"[{d['id']}] {d['content'][:200]}..."
        for d in state["retrieved_docs"]
    ])

    # Check if SQL returned empty results
    sql_results_str = json.dumps(state["sql_results"]) if state["sql_results"] else ""
    if state["sql"] and not state["sql_results"]:
        # Query executed but returned no data - inform synthesizer
        sql_results_str = "NO_DATA_FOUND: The SQL query executed successfully but returned 0 rows. No matching records exist in the database for the specified criteria."

    try:
        result = synthesizer(
            question=question,
            format_hint=format_hint,
            retrieved_docs=doc_context,
            sql_results=sql_results_str,
            sql_used=state["sql"]
        )

        state["final_answer"] = result.final_answer
        state["explanation"] = result.explanation
        state["citations"] = result.citations if isinstance(result.citations, list) else []

    except Exception as e:

    
        error_str = str(e)
        final_answer = None

        if "final_answer" in error_str:
            try:
                match = re.search(r'"final_answer":\s*"?([^"}\n]+)"?', error_str)
                if match:
                    final_answer = match.group(1).strip().strip('"')
            except:
                pass

        if not final_answer:
            if state["sql_results"]:
                try:
                    if isinstance(state["sql_results"], list) and len(state["sql_results"]) > 0:
                        first_result = state["sql_results"][0]
                        if isinstance(first_result, dict):
                            final_answer = str(list(first_result.values())[0])
                except:
                    pass

        if not final_answer:
            final_answer = "Unable to extract answer"
            state["should_repair"] = True

        state["final_answer"] = final_answer
        state["explanation"] = "Answer extracted from incomplete synthesizer response due to model limitations."
        state["citations"] = []

        state["trace"].append({
            "node": "synthesizer",
            "status": "partial_recovery",
            "error": str(e)[:200],
            "extracted_answer": final_answer,
            "timestamp": datetime.now().isoformat()
        })

    state["trace"].append({
        "node": "synthesizer",
        "final_answer": state["final_answer"],
        "citations": state["citations"],
        "timestamp": datetime.now().isoformat()
    })

    return state


def extract_json_from_text(text: str) -> Optional[str]:
    """Extract JSON from text (may be wrapped in markdown or explanation)."""
    if not text:
        return None


    try:
        json.loads(text)
        return text
    except (json.JSONDecodeError, ValueError):
        pass


    for pattern in [r'```json\s*(.*?)\s*```', r'```\s*(.*?)\s*```']:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            json_text = match.group(1).strip()
            try:
                json.loads(json_text)
                return json_text
            except (json.JSONDecodeError, ValueError):
                pass


    for pattern in [r'\{.*\}', r'\[.*\]']:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            json_text = match.group(0)
            try:
                json.loads(json_text)
                return json_text
            except (json.JSONDecodeError, ValueError):
                pass

    return None


def repair_loop(state: GraphState) -> GraphState:
    """Node 7: Validate output and repair if needed (max 2 retries)."""
    answer = state["final_answer"]
    format_hint = state["format_hint"]
    repair_count = state.get("repair_count", 0)


    is_valid = True
    error_msg = ""
    cleaned_answer = answer

    if "{" in format_hint or "[" in format_hint:
        try:
            json.loads(answer)
        except (json.JSONDecodeError, ValueError) as e:
        
            extracted = extract_json_from_text(answer)
            if extracted:
                cleaned_answer = extracted
                state["final_answer"] = cleaned_answer
            else:
                is_valid = False
                error_msg = f"Invalid JSON: {str(e)}. Expected format: {format_hint}"


    if state["sql_error"] and state["route"] in ["sql", "hybrid"]:
        is_valid = False
        error_msg = f"SQL execution failed: {state['sql_error']}"

    state["trace"].append({
        "node": "repair",
        "is_valid": is_valid,
        "error": error_msg,
        "repair_count": repair_count,
        "timestamp": datetime.now().isoformat()
    })

    if not is_valid and repair_count < 2:
        state["repair_count"] = repair_count + 1
        state["should_repair"] = True
    else:
        state["confidence"] = calculate_confidence(state)
        state["should_repair"] = False
        status = "✓ VALID" if is_valid else f"✗ INVALID (maxed out)"

    return state


def checkpointer(state: GraphState, trace_file: str = "trace.jsonl") -> GraphState:
    """Node 8: Log execution trace to file."""
    trace_entry = {
        "question": state["question"],
        "route": state["route"],
        "format_hint": state["format_hint"],
        "final_answer": state["final_answer"],
        "explanation": state["explanation"],
        "citations": state["citations"],
        "confidence": state["confidence"],
        "repair_count": state["repair_count"],
        "trace_events": state["trace"],
        "timestamp": datetime.now().isoformat()
    }

    # Append to trace file
    with open(trace_file, "a") as f:
        f.write(json.dumps(trace_entry) + "\n")

    state["trace"].append({
        "node": "checkpointer",
        "trace_file": trace_file,
        "timestamp": datetime.now().isoformat()
    })

    return state


def calculate_confidence(state: GraphState) -> float:
    """Calculate confidence score: (avg_retrieval_score + sql_success + format_match) / 3."""
    # Average retrieval score
    retrieval_scores = [d["score"] for d in state["retrieved_docs"]]
    avg_retrieval = sum(retrieval_scores) / len(retrieval_scores) if retrieval_scores else 0.0

    # SQL success (0 or 1)
    sql_success = 0.0 if state["sql_error"] else 1.0


    format_match = 1.0 if state["final_answer"].strip() else 0.0

    # Down-weight if repaired
    repair_penalty = (1 - 0.2 * state["repair_count"])

    confidence = ((avg_retrieval + sql_success + format_match) / 3.0) * repair_penalty
    return round(confidence, 3)


def should_execute_sql(state: GraphState) -> str:
    """Conditional edge: determine if SQL execution is needed."""
    route = state["route"]
    decision = "skip_sql" if route == "rag" else "execute_sql"
    return decision


def should_retry(state: GraphState) -> str:
    """Conditional edge: determine if repair is needed."""
    decision = "retry_sql" if state.get("should_repair") else "finalize"
    return decision


class HybridRetailAgent:
    """LangGraph-based hybrid RAG+SQL agent."""

    def __init__(
        self,
        docs_dir: str = "docs",
        db_path: str = "data/northwind.sqlite",
        trace_file: str = "trace.jsonl"
    ):
        """Initialize agent with retriever, database, and DSPy modules."""
        self.retriever = TFIDFRetriever(docs_dir)
        self.db = SQLiteDB(db_path)

        # Initialize DSPy modules
        self.router = Router()
        self.nl_to_sql = NLToSQLModule()
        self.synthesizer = SynthesizerModule()

        self.trace_file = trace_file
        self._build_graph()

    def _build_graph(self) -> None:
        """Construct the LangGraph workflow."""
        workflow = StateGraph(GraphState)

    
        workflow.add_node(
            "router",
            lambda state: route_query(state, self.router)
        )
        workflow.add_node(
            "retriever",
            lambda state: retrieve_docs(state, self.retriever)
        )
        workflow.add_node(
            "planner",
            extract_constraints
        )
        workflow.add_node(
            "nl_to_sql",
            lambda state: generate_sql(state, self.nl_to_sql, self.db)
        )
        workflow.add_node(
            "executor",
            lambda state: execute_sql(state, self.db)
        )
        workflow.add_node(
            "synthesizer",
            self._synthesizer_wrapper
        )
        workflow.add_node(
            "repair",
            repair_loop
        )
        workflow.add_node(
            "checkpointer",
            lambda state: checkpointer(state, self.trace_file)
        )

    
        workflow.set_entry_point("router")

    
        workflow.add_edge("router", "retriever")
        workflow.add_edge("retriever", "planner")

        # Conditional routing: skip SQL if RAG-only
        workflow.add_conditional_edges(
            "planner",
            should_execute_sql,
            {
                "skip_sql": "synthesizer",
                "execute_sql": "nl_to_sql"
            }
        )

        workflow.add_edge("nl_to_sql", "executor")
        workflow.add_edge("executor", "synthesizer")
        workflow.add_edge("synthesizer", "repair")

        # Conditional routing: retry or finalize
        workflow.add_conditional_edges(
            "repair",
            should_retry,
            {
                "retry_sql": "nl_to_sql",  # Regenerate SQL
                "finalize": "checkpointer"
            }
        )

        workflow.add_edge("checkpointer", END)

        self.graph = workflow.compile()

    def _synthesizer_wrapper(self, state: GraphState) -> GraphState:
        """Wrapper to handle synthesizer state."""
        # For RAG-only, pass empty SQL context
        if state["route"] == "rag":
            state["sql"] = ""
            state["sql_results"] = []

        result = synthesize_answer(state, self.synthesizer)
        return result

    def run(self, question: str, format_hint: str) -> Dict[str, Any]:
        """Execute the agent on a question."""
        initial_state = GraphState(
            question=question,
            format_hint=format_hint,
            route="",
            retrieved_docs=[],
            constraints={},
            sql="",
            sql_results=[],
            sql_error="",
            final_answer="",
            explanation="",
            citations=[],
            confidence=0.0,
            repair_count=0,
            should_repair=False,
            trace=[]
        )

        final_state = self.graph.invoke(initial_state, config={"recursion_limit": 20})

        return {
            "id": "",  # Will be set by caller
            "final_answer": final_state["final_answer"],
            "sql": final_state["sql"],
            "confidence": final_state["confidence"],
            "explanation": final_state["explanation"],
            "citations": final_state["citations"]
        }

    def close(self) -> None:
        """Cleanup resources."""
        self.db.close()


if __name__ == "__main__":
    # Quick test
    agent = HybridRetailAgent()

    result = agent.run(
        question="What is the return policy for unopened beverages?",
        format_hint="int"
    )
    agent.close()
