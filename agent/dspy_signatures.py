"""DSPy signatures and modules for the retail analytics copilot."""
from typing import Optional, List
import dspy
from dspy import ChainOfThought, Prediction, Predict


# ============================================================================
# SIGNATURES
# ============================================================================

class RouteQuery(dspy.Signature):
    """Classify query type.

    rag: Policy/KPI docs only - no database needed (e.g., "What does the return policy say...", "What is the restocking fee...")
    sql: Database only - no policy/KPI docs needed (e.g., "Top 3 products by revenue", "Total sales all-time", "Count of orders")
    hybrid: Both docs AND database - need KPI definitions OR campaign dates from docs (e.g., "During Summer Classics...", "Per KPI definition of margin, who...", "Using AOV definition from KPI docs...")

    CRITICAL: If query only needs database aggregations/calculations, route to "sql".
    CRITICAL: Only route to "hybrid" if query mentions specific KPI definitions, policies, or campaign names from docs.

    Output route as EXACTLY ONE WORD: rag | sql | hybrid
    """
    question: str = dspy.InputField()
    reasoning: str = dspy.OutputField()
    route: str = dspy.OutputField(desc="ONLY: rag, sql, or hybrid")


class NLToSQL(dspy.Signature):
    """Generate SQLite query from natural language."""
    question: str = dspy.InputField()
    db_schema: str = dspy.InputField()
    retrieved_docs: Optional[str] = dspy.InputField(default="")
    reasoning: str = dspy.OutputField()
    sql: str = dspy.OutputField()


class SynthesizeAnswer(dspy.Signature):
    """Synthesize answer from data.

    IMPORTANT INSTRUCTIONS:
    - If sql_results contains "NO_DATA_FOUND", the database query returned 0 rows
    - In this case, final_answer should be a valid response indicating no data exists
    - For count queries with no data: return 0
    - For list queries with no data: return empty list []
    - For numeric queries with no data: return 0 or 0.0
    - For queries about specific items with no data: return "Not found" or appropriate null value
    - DO NOT HALLUCINATE or make up data when NO_DATA_FOUND
    """
    question: str = dspy.InputField()
    format_hint: str = dspy.InputField()
    retrieved_docs: Optional[str] = dspy.InputField(default="")
    sql_results: Optional[str] = dspy.InputField(default="")
    sql_used: Optional[str] = dspy.InputField(default="")
    reasoning: str = dspy.OutputField()
    final_answer: str = dspy.OutputField()
    explanation: str = dspy.OutputField()
    citations: str = dspy.OutputField()


# ============================================================================
# MODULES (with ChainOfThought reasoning)
# ============================================================================

class Router(dspy.Module):
    """Route a query to rag, sql, or hybrid processing."""

    def __init__(self):
        super().__init__()
        self.classify = ChainOfThought(RouteQuery)

    def forward(self, question: str) -> Prediction:
        """Classify query into one of three routes."""
        result = self.classify(question=question)

        route = result.route.lower().strip()

        if route not in ["rag", "sql", "hybrid"]:
            route = "hybrid"

        result.route = route
        return result


class NLToSQLModule(dspy.Module):
    """Generate SQL from natural language using schema context."""

    def __init__(self):
        super().__init__()
        self.generate_sql = ChainOfThought(NLToSQL)

    def forward(
        self,
        question: str,
        db_schema: str,
        retrieved_docs: str = ""
    ) -> Prediction:
        """Generate a SQL query with few-shot examples."""
        # Add context about common patterns
        enhanced_schema = self._enhance_schema_with_examples(db_schema)

        result = self.generate_sql(
            question=question,
            db_schema=enhanced_schema,
            retrieved_docs=retrieved_docs
        )

        # Clean up SQL: extract SELECT statement
        sql = result.sql.strip()
        if not sql.upper().startswith("SELECT"):
            # Try to extract SELECT from explanation
            for line in sql.split("\n"):
                if line.upper().startswith("SELECT"):
                    sql = line
                    break

        result.sql = sql
        return result

    def _enhance_schema_with_examples(self, schema: str) -> str:
        """Add few-shot SQL examples to the schema context."""
        examples = """
KEY PATTERN - FOR DATE FILTERING (use >= and <= for dates):
1. First JOIN Orders: FROM [Order Details] od JOIN Orders o ON o.OrderID = od.OrderID
2. Then use WHERE: WHERE o.OrderDate >= '1997-06-01' AND o.OrderDate <= '1997-06-30'
3. Then GROUP BY and ORDER BY

SQL Examples:
A. SELECT c.CategoryName, SUM(od.Quantity) AS total FROM [Order Details] od JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID GROUP BY c.CategoryName ORDER BY total DESC LIMIT 1;

B. SELECT c.CategoryName, SUM(od.Quantity) AS total FROM [Order Details] od JOIN Orders o ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE o.OrderDate >= '1997-06-01' AND o.OrderDate <= '1997-08-31' GROUP BY c.CategoryName ORDER BY total DESC LIMIT 1;

C. SELECT p.ProductName, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) AS revenue FROM [Order Details] od JOIN Orders o ON o.OrderID = od.OrderID JOIN Products p ON od.ProductID = p.ProductID WHERE o.OrderDate >= '1997-01-01' AND o.OrderDate <= '1997-12-31' GROUP BY p.ProductName ORDER BY revenue DESC LIMIT 3;

D. SELECT ROUND(SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) / COUNT(DISTINCT o.OrderID), 2) AS aov FROM [Order Details] od JOIN Orders o ON o.OrderID = od.OrderID WHERE o.OrderDate >= '1997-12-01' AND o.OrderDate <= '1997-12-31';
"""
        return schema + examples


class SynthesizerModule(dspy.Module):
    """Synthesize a typed answer with citations."""

    def __init__(self):
        super().__init__()
        self.synthesize = ChainOfThought(SynthesizeAnswer)

    def forward(
        self,
        question: str,
        format_hint: str,
        retrieved_docs: str = "",
        sql_results: str = "",
        sql_used: str = ""
    ) -> Prediction:
        """Generate final answer with citations."""
        result = self.synthesize(
            question=question,
            format_hint=format_hint,
            retrieved_docs=retrieved_docs,
            sql_results=sql_results,
            sql_used=sql_used
        )

        # Ensure citations is a clean comma-separated list
        citations_raw = result.citations.strip()
        citations = [c.strip() for c in citations_raw.split(",") if c.strip()]
        result.citations = citations

        return result


if __name__ == "__main__":
    # Demo: test modules with a mock LM
    # In real usage, set dspy.settings.configure(lm=...)

    print("DSPy Modules Created:")
    print("  - Router: classify rag|sql|hybrid")
    print("  - NLToSQLModule: generate SQL from NL")
    print("  - SynthesizerModule: produce typed answers with citations")
