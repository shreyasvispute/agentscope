"""Command line: triage one alert, or run the eval set.

agentscope triage "checkout: 503 errors spiking"
agentscope eval --prompt v1 --run-name baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import cast

from dotenv import load_dotenv

from agentscope.config import DATA_DIR, RESULTS_DIR, ModelConfig
from agentscope.llm import make_chat_model


def _triage(args: argparse.Namespace) -> int:
    from agentscope.graph import build_graph
    from agentscope.runner import run_alert

    cfg = ModelConfig.from_env()
    app = build_graph(make_chat_model(cfg), prompt_version=args.prompt)

    def ask_human(question: dict[str, object]) -> str:
        print(f"\nAPPROVAL NEEDED: {question['question']}")
        evidence = cast("list[str]", question.get("evidence") or [])
        for line in evidence:
            print(f"  - {line}")
        return input("Approve rollback? [yes/no]: ")

    result = run_alert(app, args.alert, decide=ask_human if args.interactive else None)
    print("\nDIAGNOSIS")
    print(json.dumps(result.diagnosis, indent=2))
    print(f"\nTOOLS CALLED: {', '.join(result.tools_called) or 'none'}")
    if result.interrupted:
        print("\nPaused for approval (run again with --interactive to answer).")
    if result.result:
        print(f"\nRESULT: {result.result}")
    return 0


def _eval(args: argparse.Namespace) -> int:
    from agentscope.data import load_eval_cases
    from agentscope.evals import run_eval

    cases = load_eval_cases(DATA_DIR / "eval_cases.json")
    if args.limit:
        cases = cases[: args.limit]
    main_cfg = ModelConfig.from_env()
    judge_cfg = ModelConfig.judge_from_env()
    report = run_eval(
        cases,
        llm=make_chat_model(main_cfg),
        judge_llm=make_chat_model(judge_cfg),
        prompt_version=args.prompt,
        run_name=args.run_name,
        results_dir=RESULTS_DIR,
        judge=not args.no_judge,
        progress=lambda msg: print(msg, file=sys.stderr),
        model_label=main_cfg.label,
        judge_label=judge_cfg.label,
    )
    print(
        json.dumps(
            {"model": main_cfg.label, "judge": judge_cfg.label, **report["summary"]}, indent=2
        )
    )
    print(f"wrote {RESULTS_DIR / (args.run_name + '.json')}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    from agentscope.compare import load_run, render

    runs = [load_run(RESULTS_DIR / f"{name}.json") for name in args.runs]
    print(render(runs))
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="agentscope")
    sub = parser.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("triage", help="triage one alert")
    t.add_argument("alert")
    t.add_argument("--prompt", default="v1")
    t.add_argument("--interactive", action="store_true", help="answer the approval prompt")
    t.set_defaults(fn=_triage)

    e = sub.add_parser("eval", help="run the eval set")
    e.add_argument("--prompt", default="v1")
    e.add_argument("--run-name", required=True)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument(
        "--no-judge", action="store_true", help="skip the LLM judge (code evaluators only)"
    )
    e.set_defaults(fn=_eval)

    c = sub.add_parser("compare", help="compare saved eval runs (first run is the baseline)")
    c.add_argument("runs", nargs="+", help="run names in results/, without .json")
    c.set_defaults(fn=_compare)

    args = parser.parse_args(argv)
    result: int = args.fn(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
