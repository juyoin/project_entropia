"""
Shared utilities for Project Entropia.

Utilities are centralized per the ENTROPIC-5 Axiomatic Model to keep
cross-cutting concerns consistent across modules.
"""

from dotenv import load_dotenv


def load_env() -> None:
    """Load environment variables from a local .env file if present."""
    load_dotenv()
