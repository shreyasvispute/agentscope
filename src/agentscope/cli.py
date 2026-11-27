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

from agentscope import variance
from agentscope.config import DATA_DIR, RESULTS_DIR, ModelConfig
from agentscope.llm import make_chat_model
from agentscope.variance import repeat_names


def _triage(args: argparse.Namespace) -> int:
    from agentscope.graph import build_graph
    from agentscope.runner import run_alert

    cfg = ModelConfig.from_env()
    app = build_graph(
        make_chat_model(cfg), prompt_version=args.prompt, structured_method=cfg.structured_method
    )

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

    cases = load_eval_cases(DATA_DIR / "eval_cases.json", split=args.split)
    if args.limit:
        cases = cases[: args.limit]
    main_cfg = ModelConfig.from_env()
    judge_cfg = ModelConfig.judge_from_env()
    names = [args.run_name] if args.repeats == 1 else repeat_names(args.run_name, args.repeats)
    reports = []
    for name in names:
        report = run_eval(
            cases,
            llm=make_chat_model(main_cfg),
            judge_llm=make_chat_model(judge_cfg),
            prompt_version=args.prompt,
            run_name=name,
            results_dir=RESULTS_DIR,
            judge=not args.no_judge,
            progress=lambda msg: print(msg, file=sys.stderr),
            model_label=main_cfg.label,
            judge_label=judge_cfg.label,
            structured_method=main_cfg.structured_method,
            judge_structured_method=judge_cfg.structured_method,
        )
        reports.append(report)
        print(
            json.dumps(
                {"model": main_cfg.label, "judge": judge_cfg.label, **report["summary"]}, indent=2
            )
        )
        print(f"wrote {RESULTS_DIR / (name + '.json')}")
    if len(reports) > 1:
        print("\n" + variance.render(variance.aggregate(reports)))
    return 0


def _judge_check(args: argparse.Namespace) -> int:
    from agentscope.judge_check import run_check

    judge_cfg = ModelConfig.judge_from_env()
    result = run_check(
        make_chat_model(judge_cfg),
        structured_method=judge_cfg.structured_method,
        sleep_s=args.sleep,
        limit=args.limit,
        progress=lambda msg: print(msg, file=sys.stderr),
    )
    result["judge"] = judge_cfg.label
    out = RESULTS_DIR / f"{args.name}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k not in ("rows", "disagreements")}
    print(json.dumps(summary, indent=2))
    for d in result["disagreements"]:
        print(f"DISAGREE {d['case_id']}: human={d['human']} judge={d['judge']} | {d['judge_why']}")
    print(f"wrote {out}")
    return 0


def _variance(args: argparse.Namespace) -> int:
    from agentscope.compare import load_run

    runs = [load_run(RESULTS_DIR / f"{name}.json") for name in args.runs]
    print(variance.render(variance.aggregate(runs)))
    return 0


def _index(args: argparse.Namespace) -> int:
    from agentscope.hybrid import HybridRetriever
    from agentscope.search import build_hybrid

    retriever = build_hybrid(False)
    assert isinstance(retriever, HybridRetriever)
    print("pgvector table is in sync with the runbooks")
    return 0


def _retrieve(args: argparse.Namespace) -> int:
    from agentscope.retrieval_eval import render_explain
    from agentscope.search import build_hybrid

    retriever = build_hybrid(args.rerank)
    result = retriever.retrieve(args.query, args.k, rerank=args.rerank)
    print(render_explain(result))
    for h in result.hits:
        print(f"\n[{h.final_rank}] {h.chunk.source}\n{h.chunk.text}")
    return 0


def _retrieval_eval(args: argparse.Namespace) -> int:
    from agentscope.retrieval_eval import MODES, load_queries, render, run
    from agentscope.search import build_hybrid

    modes = MODES if args.rerank else tuple(m for m in MODES if m != "hybrid+rerank")
    retriever = build_hybrid(args.rerank)
    result = run(
        load_queries(DATA_DIR / "retrieval_queries.json"),
        retriever,
        modes=modes,
        progress=lambda msg: print(msg, file=sys.stderr),
    )
    out = RESULTS_DIR / f"{args.name}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    print(f"\nwrote {out}")
    return 0


def _dataset_upload(args: argparse.Namespace) -> int:
    from langsmith import Client

    from agentscope.data import load_eval_cases
    from agentscope.experiments import upload_dataset

    cases = load_eval_cases(DATA_DIR / "eval_cases.json")
    counts = upload_dataset(Client(), cases, args.dataset)
    print(f"dataset {args.dataset}: {counts}")
    return 0


def _experiment(args: argparse.Namespace) -> int:
    from langsmith import Client

    from agentscope.experiments import run_experiment

    main_cfg = ModelConfig.from_env()
    judge_cfg = ModelConfig.judge_from_env()
    results = run_experiment(
        Client(),
        llm=make_chat_model(main_cfg),
        judge_llm=make_chat_model(judge_cfg),
        prompt_version=args.prompt,
        experiment_prefix=args.name,
        dataset_name=args.dataset,
        split=args.split,
        repetitions=args.repeats,
        judge=not args.no_judge,
        model_label=main_cfg.label,
        judge_label=judge_cfg.label,
        structured_method=main_cfg.structured_method,
        judge_structured_method=judge_cfg.structured_method,
    )
    print(f"experiment: {results.experiment_name}")
    return 0


def _trace_view(args: argparse.Namespace) -> int:
    from agentscope.otel import SPANS_FILE, render_trace

    path = SPANS_FILE
    if not path.exists():
        print(f"no spans yet at {path}; run with AGENTSCOPE_OTEL=1")
        return 1
    print(render_trace(path.read_text(encoding="utf-8").splitlines(), args.trace_id, args.last))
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
        "--split", choices=("dev", "heldout"), default=None, help="only this split (default: all)"
    )
    e.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="run the set N times as <run-name>_r1.._rN and report the spread",
    )
    e.add_argument(
        "--no-judge", action="store_true", help="skip the LLM judge (code evaluators only)"
    )
    e.set_defaults(fn=_eval)

    c = sub.add_parser("compare", help="compare saved eval runs (first run is the baseline)")
    c.add_argument("runs", nargs="+", help="run names in results/, without .json")
    c.set_defaults(fn=_compare)

    j = sub.add_parser("judge-check", help="grade the judge against hand labels")
    j.add_argument("--name", default="judge_check")
    j.add_argument("--sleep", type=float, default=0.0, help="seconds between judge calls")
    j.add_argument("--limit", type=int, default=0)
    j.set_defaults(fn=_judge_check)

    v = sub.add_parser("variance", help="spread across saved repeat runs")
    v.add_argument("runs", nargs="+", help="run names in results/, without .json")
    v.set_defaults(fn=_variance)

    ix = sub.add_parser("index", help="embed the runbooks into pgvector (skips if unchanged)")
    ix.set_defaults(fn=_index)

    r = sub.add_parser("retrieve", help="search the runbooks and show every retrieval stage")
    r.add_argument("query")
    r.add_argument("-k", type=int, default=3)
    r.add_argument("--rerank", action="store_true", help="add the LLM rerank stage")
    r.set_defaults(fn=_retrieve)

    re_ = sub.add_parser("retrieval-eval", help="BM25 vs vector vs hybrid on labelled queries")
    re_.add_argument("--name", default="retrieval_eval")
    re_.add_argument("--rerank", action="store_true", help="also score the LLM rerank stage")
    re_.set_defaults(fn=_retrieval_eval)

    du = sub.add_parser("dataset-upload", help="copy the eval cases into a LangSmith dataset")
    du.add_argument("--dataset", default="agentscope-triage")
    du.set_defaults(fn=_dataset_upload)

    ex = sub.add_parser("experiment", help="run the eval as a LangSmith experiment")
    ex.add_argument("--name", required=True, help="experiment name prefix")
    ex.add_argument("--dataset", default="agentscope-triage")
    ex.add_argument("--prompt", default="v1")
    ex.add_argument("--split", choices=("dev", "heldout"), default=None)
    ex.add_argument("--repeats", type=int, default=1)
    ex.add_argument("--no-judge", action="store_true")
    ex.set_defaults(fn=_experiment)

    tv = sub.add_parser(
        "trace-view", help="print OpenTelemetry spans from results/otel_spans.jsonl"
    )
    tv.add_argument("--trace-id", default=None, help="a trace id prefix (default: newest)")
    tv.add_argument("--last", type=int, default=1, help="how many newest traces to show")
    tv.set_defaults(fn=_trace_view)

    args = parser.parse_args(argv)
    result: int = args.fn(args)
    return result


if __name__ == "__main__":
    sys.exit(main())
