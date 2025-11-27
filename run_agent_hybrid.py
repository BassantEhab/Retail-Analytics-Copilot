"""Main CLI entry point for the retail analytics copilot."""
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import click
import dspy
from rich.console import Console
from rich.progress import Progress

from agent.graph_hybrid import HybridRetailAgent


console = Console()


def configure_lm() -> None:
    """Configure DSPy with Ollama (phi3.5:3.8b-mini-instruct)."""
    try:
        lm = dspy.LM(
            model="ollama/phi3.5:3.8b-mini-instruct-q4_K_M",
            api_base="http://localhost:11434",
            temperature=0.5,
            max_tokens=800,
            timeout=300
        )
        dspy.configure(lm=lm)
    except Exception as e:
        raise Exception(f"Ollama not available: {e}")


def load_eval_set(batch_file: str) -> list:
    """Load evaluation set from JSONL file."""
    questions = []
    with open(batch_file, "r") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    return questions


def validate_output(result: Dict[str, Any], question: Dict[str, Any]) -> Dict[str, bool]:
    """Validate that result matches the output contract."""
    format_hint = question.get("format_hint", "")
    final_answer = result.get("final_answer", "")

    validation = {
        "has_final_answer": bool(final_answer),
        "has_sql": "sql" in result,
        "has_confidence": "confidence" in result,
        "has_explanation": "explanation" in result,
        "has_citations": isinstance(result.get("citations"), list),
        "format_match": _check_format_match(final_answer, format_hint)
    }

    return validation


def _check_format_match(answer: str, format_hint: str) -> bool:
    """Check if answer roughly matches the expected format."""
    if not answer:
        return False

    if "int" in format_hint:
        try:
            int(answer)
            return True
        except ValueError:
            return False

    if "float" in format_hint:
        try:
            float(answer)
            return True
        except ValueError:
            return False

    if "{" in format_hint or "[" in format_hint:
        try:
            json.loads(answer)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    return True


@click.command()
@click.option(
    "--batch",
    required=True,
    help="Path to evaluation JSONL file with questions"
)
@click.option(
    "--out",
    required=True,
    help="Path to output JSONL file for results"
)
@click.option(
    "--trace",
    default="trace.jsonl",
    help="Path to execution trace file"
)
@click.option(
    "--docs",
    default="docs",
    help="Path to document corpus directory"
)
@click.option(
    "--db",
    default="data/northwind.sqlite",
    help="Path to SQLite database file"
)
def main(batch: str, out: str, trace: str, docs: str, db: str):
    """Run the retail analytics copilot on a batch of questions."""
    console.print("[bold cyan]Retail Analytics Copilot[/bold cyan]")
    console.print(f"Batch file: {batch}")
    console.print(f"Output file: {out}")
    console.print(f"Trace file: {trace}")
    console.print()

    # Configure Language Model (Ollama + phi3.5)
    try:
        configure_lm()
        console.print("[green]✓ LM configured (Ollama/phi3.5)[/green]")
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)

    console.print()

    # Load evaluation set
    if not Path(batch).exists():
        console.print(f"[red]Error: Batch file not found: {batch}[/red]")
        sys.exit(1)

    questions = load_eval_set(batch)
    console.print(f"[green]✓ Loaded {len(questions)} questions[/green]")
    console.print()

    # Initialize agent
    try:
        agent = HybridRetailAgent(docs_dir=docs, db_path=db, trace_file=trace)
        console.print("[green]✓ Agent initialized[/green]")
    except Exception as e:
        console.print(f"[red]Error initializing agent: {e}[/red]")
        sys.exit(1)

    # Process questions and write results incrementally
    stats = {
        "total": len(questions),
        "success": 0,
        "error": 0,
        "format_match": 0
    }

    with open(out, "w") as out_file:
        with Progress() as progress:
            task = progress.add_task(
                "[cyan]Processing questions...",
                total=len(questions)
            )

            for question in questions:
                try:
                    q_id = question["id"]
                    q_text = question["question"]
                    format_hint = question.get("format_hint", "")

                    # Run agent
                    result = agent.run(q_text, format_hint)
                    result["id"] = q_id

                    # Validate output
                    validation = validate_output(result, question)

                    if validation["has_final_answer"]:
                        stats["success"] += 1
                        if validation["format_match"]:
                            stats["format_match"] += 1

                    # Write result immediately
                    out_file.write(json.dumps(result) + "\n")
                    out_file.flush()

                except Exception as e:
                    console.print(f"[red]Error on question {q_id}: {e}[/red]")
                    stats["error"] += 1

                    error_detail = {
                        "id": question["id"],
                        "final_answer": "",
                        "sql": "",
                        "confidence": 0.0,
                        "explanation": f"Error: {str(e)}",
                        "citations": []
                    }

                    # Write error result immediately
                    out_file.write(json.dumps(error_detail) + "\n")
                    out_file.flush()

                    # Also log to trace file for debugging
                    with open(trace, "a") as f:
                        error_entry = {
                            "question": q_text,
                            "error": str(e),
                            "error_type": type(e).__name__,
                            "timestamp": datetime.now().isoformat()
                        }
                        f.write(json.dumps(error_entry) + "\n")

                progress.update(task, advance=1)

    agent.close()

    console.print()
    console.print("[bold green]Results Summary[/bold green]")
    console.print(f"  Total:         {stats['total']}")
    console.print(f"  Success:       {stats['success']}/{stats['total']}")
    console.print(f"  Format Match:  {stats['format_match']}/{stats['total']}")
    console.print(f"  Errors:        {stats['error']}")
    console.print()
    console.print(f"[green]✓ Results written to: {out}[/green]")
    console.print(f"[green]✓ Trace written to: {trace}[/green]")


if __name__ == "__main__":
    main()
