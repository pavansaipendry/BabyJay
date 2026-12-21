"""
Talk to the LangGraph version of BabyJay from a terminal.

    python -m app.graph "who teaches EECS 168?"              one question, then exit
    python -m app.graph                                      chat; history carries over
    python -m app.graph --variant few_shot_cot "..."         any of config.PROMPT_VARIANTS
    python -m app.graph --show-context "..."                 also print sub-queries, source, context
    python -m app.graph --mermaid                            print the graph as Mermaid, no keys needed

Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and the data/ folder, like app/rag/chat.py.
Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to see each run in LangSmith.
"""

import argparse
import sys
from typing import List, Optional

from app.graph.config import DEFAULT_VARIANT, PROMPT_VARIANTS
from app.graph.state import GraphOutput, Message


def _print_turn(out: GraphOutput, show_context: bool) -> None:
    print(out["answer"])
    if show_context:
        print()
        print(f"  kind:        {out['response_kind']}")
        print(f"  sub-queries: {out['sub_queries']}")
        print(f"  source:      {out['source']}  ({len(out['results'])} results)")
        if out["context"]:
            print("  context:")
            for line in out["context"].splitlines():
                print(f"    {line}")


def mermaid() -> str:
    """The graph's shape as Mermaid, built on the offline fakes so no keys are needed."""
    from tests.graph.fakes import make_fake_deps
    from app.graph.graph import build_graph, build_retrieve_subgraph

    deps, _ = make_fake_deps()
    top = build_graph(deps).get_graph().draw_mermaid()
    sub = build_retrieve_subgraph(deps).get_graph().draw_mermaid()
    return f"%% top-level graph\n{top}\n%% retrieve subgraph (one per sub-query)\n{sub}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.graph", description="BabyJay on LangGraph")
    parser.add_argument("question", nargs="*", help="ask one question and exit; omit to chat")
    parser.add_argument("--variant", default=DEFAULT_VARIANT, choices=PROMPT_VARIANTS)
    parser.add_argument("--show-context", action="store_true", help="print sub-queries, source and context")
    parser.add_argument("--mermaid", action="store_true", help="print the graph as Mermaid and exit")
    args = parser.parse_args(argv)

    if args.mermaid:
        print(mermaid())
        return 0

    from app.graph.graph import ask

    if args.question:
        _print_turn(ask(" ".join(args.question), variant=args.variant), args.show_context)
        return 0

    history: List[Message] = []
    print(f"BabyJay ({args.variant}). Empty line or Ctrl-D to quit, /reset to clear history.")
    while True:
        try:
            question = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            return 0
        if question == "/reset":
            history.clear()
            print("(history cleared)")
            continue
        out = ask(question, history=history, variant=args.variant)
        print("\nbabyjay> ", end="")
        _print_turn(out, args.show_context)
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": out["answer"]})


if __name__ == "__main__":
    sys.exit(main())
