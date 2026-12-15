"""Command for showing version information.

This module implements the 'tcrl version' command.
"""

import click


@click.command()
def cli():
    """Show version information."""
    try:
        # Lazy import version only when needed
        from tcrl._version import __version__

        click.echo(f"tcrl {__version__}")
    except ImportError:
        click.echo("tcrl (version unavailable)")
