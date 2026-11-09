"""Entrypoint alias for running the RAG CLI."""

import fire
from src.__main__ import RagCLI


if __name__ == "__main__":
    fire.Fire(RagCLI)
