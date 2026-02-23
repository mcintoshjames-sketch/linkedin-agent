#!/usr/bin/env python3
"""Interactive CLI for the LinkedIn job search agent."""

from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agent import JobSearchAgent
from config import load_config

console = Console()


def main() -> None:
    config = load_config()
    agent = JobSearchAgent(config)

    console.print(
        Panel(
            "[bold]LinkedIn Job Search Agent[/bold]\n"
            f"Model: {config.xai_model}\n\n"
            "Tell me what kind of job you're looking for.\n"
            "Type [bold cyan]/reset[/bold cyan] to clear history, "
            "[bold cyan]/quit[/bold cyan] to exit.",
            title="linkedin-agent",
            border_style="blue",
        )
    )

    while True:
        try:
            user_input = console.input("\n[bold green]You:[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "/q"):
            console.print("Bye!")
            break

        if user_input.lower() == "/reset":
            agent.reset()
            console.print("[dim]Conversation cleared.[/dim]")
            continue

        with console.status("[bold cyan]Searching & thinking...[/bold cyan]", spinner="dots"):
            response = agent.chat(user_input)

        console.print()
        console.print(Markdown(response))


if __name__ == "__main__":
    main()
