import hashlib
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from cache import SemanticCache
from gemini_client import chat

console = Console()


def get_context_hash(conversation_history, last_n=2):
    """
    Build a lightweight hash of the most recent conversation turns.

    This hash is used to scope cache reuse to a similar local context so that
    semantically similar queries from different parts of a conversation are
    less likely to incorrectly share the same cached response.
    """
    recent = (
        conversation_history[-last_n:]
        if len(conversation_history) >= last_n
        else conversation_history
    )
    context_str = " ".join([message["content"] for message in recent])
    return hashlib.md5(context_str.encode()).hexdigest()


def print_welcome():
    """
    Render the CLI welcome banner.
    """
    console.print(
        Panel.fit(
            "[bold cyan]Semantic Cache Chatbot[/bold cyan]\n"
            "[dim]Powered by Gemini + all-MiniLM-L6-v2[/dim]\n"
            "[dim]Type 'exit' to quit, 'stats' to see cache metrics[/dim]",
            border_style="cyan"
        )
    )


def print_stats(cache):
    """
    Display session-level cache metrics in a formatted table.
    """
    stats = cache.get_stats()

    table = Table(title="Session Stats", border_style="cyan")
    table.add_column("Metric", style="bold")
    table.add_column("Value", style="cyan")
    table.add_row("Total Queries", str(stats["total_queries"]))
    table.add_row("Cache Hits", str(stats["cache_hits"]))
    table.add_row("Hit Rate", f"{stats['hit_rate']}%")
    table.add_row("Estimated Tokens Saved", str(stats["tokens_saved"]))

    console.print(table)


def main():
    """
    Run the interactive CLI chatbot loop.

    Workflow:
    1. Read user input
    2. Compute a lightweight context fingerprint
    3. Check the semantic cache
    4. On miss, call Gemini and store the response
    5. Persist cache entries on exit
    """
    print_welcome()

    cache = SemanticCache()
    conversation_history = []

    while True:
        try:
            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue

        if user_input.lower() == "exit":
            break

        if user_input.lower() == "stats":
            print_stats(cache)
            continue

        # Store the new user turn so both the model call and the context hash
        # reflect the current conversation state.
        conversation_history.append({
            "role": "user",
            "content": user_input
        })

        # Context hashing is currently disabled to maximize cache reuse.
        # This means cache hits are based only on semantic similarity.
        # A context-aware version (using get_context_hash) is implemented
        # but was not enabled due to reduced hit rate in testing.
        context_hash = ""

        # Attempt to satisfy the query from the semantic cache first.
        cached_response = cache.lookup(user_input, context_hash)

        if cached_response:
            console.print("\n[bold green][CACHE HIT ✓][/bold green]")
            console.print(f"[white]{cached_response}[/white]")

            conversation_history.append({
                "role": "model",
                "content": cached_response
            })
        else:
            console.print("\n[bold yellow][GENERATED][/bold yellow]")

            try:
                response_text, estimated_tokens = chat(conversation_history)
                console.print(f"[white]{response_text}[/white]")

                # Cache the generated response for future semantically similar
                # queries in a comparable local context.
                cache.store(user_input, response_text, context_hash)

                conversation_history.append({
                    "role": "model",
                    "content": response_text
                })
            except Exception as e:
                console.print(f"[bold red]Error calling Gemini: {e}[/bold red]")

                # Remove the user turn if generation failed so the conversation
                # history stays consistent with visible chatbot output.
                conversation_history.pop()

    console.print("\n[dim]Saving cache to disk...[/dim]")
    cache.save_to_disk()

    console.print("\n[bold cyan]Final Session Stats:[/bold cyan]")
    print_stats(cache)
    console.print("\n[dim]Goodbye![/dim]")


if __name__ == "__main__":
    main()