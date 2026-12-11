"""Ask one question from the shell: python -m rag_client "How long do refunds take?"

Reads RAG_BASE_URL and RAG_API_KEY from the environment.
"""

from __future__ import annotations

import argparse
import os
import sys

from rag_client import RAGClient, RAGError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="+")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--base-url", default=os.environ.get("RAG_BASE_URL", "http://localhost:8000"))
    parser.add_argument("--api-key", default=os.environ.get("RAG_API_KEY"))
    parser.add_argument("--no-stream", action="store_true")
    args = parser.parse_args()
    if not args.api_key:
        print("Set RAG_API_KEY or pass --api-key", file=sys.stderr)
        return 2

    client = RAGClient(args.base_url, args.api_key)
    question = " ".join(args.question)
    try:
        if args.no_stream:
            final = client.ask(question, args.session_id)
            print(final["answer"])
            for citation in final["citations"]:
                print(f"  {citation['label']} {citation['source']}")
            return 0
        for event in client.stream(question, args.session_id):
            if event.name == "token":
                print(event.data["text"], end="", flush=True)
            elif event.name == "reset":
                print("\n[draft retracted]", end="", flush=True)
            elif event.name == "final":
                print()
                for citation in event.data["citations"]:
                    print(f"  {citation['label']} {citation['source']}")
            elif event.name == "error":
                print(f"\n{event.data.get('detail')}", file=sys.stderr)
                return 1
    except RAGError as exc:
        print(f"{exc} (status {exc.status})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
