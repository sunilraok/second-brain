import urllib.request

import typer

from second_brain import config
from second_brain.ingest import run_ingest
from second_brain.qa import answer_question, chat_turn

app = typer.Typer(help="second-brain: a fully local RAG assistant over your personal notes")


def _check_ollama():
    try:
        urllib.request.urlopen(config.OLLAMA_BASE_URL, timeout=2)
    except Exception:
        typer.secho(
            f"Can't reach Ollama at {config.OLLAMA_BASE_URL}. "
            "Is it running? Try: brew services start ollama",
            fg=typer.colors.RED,
        )
        raise typer.Exit(1)


def _check_index():
    if not config.CHROMA_DIR.exists():
        typer.secho("No index found. Run `second-brain ingest` first.", fg=typer.colors.RED)
        raise typer.Exit(1)


@app.command()
def ingest():
    """(Re)index the notes directory into the local Chroma vector store."""
    if not config.NOTES_DIR.exists():
        typer.secho(f"Notes directory not found: {config.NOTES_DIR}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.echo(f"Indexing notes from {config.NOTES_DIR} ...")
    count = run_ingest()
    if count == 0:
        typer.secho("No .md/.txt files found -- nothing indexed.", fg=typer.colors.YELLOW)
        raise typer.Exit(1)
    typer.secho(f"Indexed {count} chunks into {config.CHROMA_DIR}", fg=typer.colors.GREEN)


@app.command()
def ask(question: str):
    """Ask a one-shot question against your indexed notes."""
    _check_ollama()
    _check_index()
    answer, sources = answer_question(question)
    typer.echo(answer)
    if sources:
        typer.echo()
        typer.secho("Sources:", bold=True)
        for s in sources:
            typer.echo(f"  - {s}")


@app.command()
def chat():
    """Interactive multi-turn chat over your indexed notes."""
    _check_ollama()
    _check_index()
    typer.echo("second-brain chat -- type 'exit' or Ctrl+D to quit.")

    history: list = []
    while True:
        try:
            query = typer.prompt("you")
        except (EOFError, KeyboardInterrupt):
            typer.echo()
            break
        if query.strip().lower() in {"exit", "quit"}:
            break

        answer, sources, history = chat_turn(history, query)
        typer.echo(f"\nassistant: {answer}\n")
        if sources:
            typer.echo("  sources: " + ", ".join(sources))


if __name__ == "__main__":
    app()
