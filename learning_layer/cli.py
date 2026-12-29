"""`layer` — the learning layer CLI.

    layer init                      create store, keys, frozen demo suites, genesis policy
    layer run --cycles 4            one roguelike run (capture -> distill -> gate -> receipt)
    layer verify                    re-derive every hash + signature + chain link from disk
    layer repro --receipt N         clean-slate re-execution of a receipted gate decision
    layer report / streak           run report + kill-condition tracker
    layer emit / export-sft         deploy skills as a prompt block / export SFT dataset
    layer ingest claude-code F      turn a deployed agent's transcript into episodes
    layer ls / show / lineage       inspect the content-addressed store
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from learning_layer import __version__
from learning_layer.store import Store, StoreError

DEFAULT_STORE = os.environ.get("LAYER_STORE", "layer-store")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    store = Store(args.store)
    try:
        return args.func(store, args) or 0
    except StoreError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="layer",
        description="learning-layer: episode capture -> distillation -> eval-gated promotion, with signed receipts.",
    )
    parser.add_argument("--store", default=DEFAULT_STORE, help=f"store root (default: {DEFAULT_STORE})")
    parser.add_argument("--version", action="version", version=f"learning-layer {__version__}")
    sub = parser.add_subparsers(metavar="command")

    p = sub.add_parser("init", help="create the store: dirs, signing key, frozen demo suites, genesis policy")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("keygen", help="generate the Ed25519 signing key")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_keygen)

    p = sub.add_parser("run", help="execute a roguelike run: N cycles against the frozen eval suite")
    p.add_argument("--agent", default="mock", choices=["mock", "claude"])
    p.add_argument("--model", default=None, help="model id for --agent claude (default: claude-opus-4-8)")
    p.add_argument("--cycles", type=int, default=4)
    p.add_argument("--k", type=int, default=3, help="calibration replicates per evaluation (default 3)")
    p.add_argument("--eval-suite", default="demo-eval-v1")
    p.add_argument("--train-suite", default="demo-train-v1")
    p.add_argument("--max-regressions", type=int, default=0)
    p.add_argument("--fresh-baseline", action="store_true",
                   help="re-evaluate the baseline each cycle (recommended for stochastic agents)")
    p.add_argument("--new-lineage", action="store_true",
                   help="start a fresh policy lineage for this agent's model")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("verify", help="verify content addresses, receipt signatures, and the chain")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("repro", help="clean-slate re-execution of a receipt's evaluation")
    p.add_argument("--receipt", type=int, required=True)
    p.set_defaults(func=cmd_repro)

    p = sub.add_parser("report", help="print a run report (default: latest run)")
    p.add_argument("--run", default=None)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("streak", help="kill-condition tracker: consecutive no-lift runs")
    p.set_defaults(func=cmd_streak)

    p = sub.add_parser("emit", help="render HEAD's promoted skills as a deployable prompt block")
    p.add_argument("--format", default="markdown", choices=["markdown", "json"])
    p.add_argument("-o", "--out", default=None)
    p.set_defaults(func=cmd_emit)

    p = sub.add_parser("export-sft", help="export completed episodes as chat-format SFT JSONL")
    p.add_argument("-o", "--out", default=None, help="default: <store>/sft/dataset.jsonl")
    p.set_defaults(func=cmd_export_sft)

    p = sub.add_parser("ingest", help="ingest external transcripts as episodes")
    p.add_argument("kind", choices=["claude-code", "cl-agent"])
    p.add_argument("path")
    p.add_argument("--label", default="unknown", choices=["unknown", "completed", "failed"])
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ls", help="list documents of a kind")
    p.add_argument("kind", choices=["episodes", "skills", "policies", "suites", "receipts", "runs"])
    p.set_defaults(func=cmd_ls)

    p = sub.add_parser("show", help="pretty-print one document (id prefix ok; receipts by seq)")
    p.add_argument("kind", choices=["episodes", "skills", "policies", "suites", "receipts", "runs"])
    p.add_argument("ref")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("lineage", help="print the promoted policy chain (genesis -> HEAD)")
    p.set_defaults(func=cmd_lineage)

    return parser


# --- commands -----------------------------------------------------------------


def cmd_init(store: Store, args) -> int:
    from learning_layer.agents.base import BASE_PROMPT
    from learning_layer.agents.mock import MockCoder
    from learning_layer.demo_tasks import EVAL_SUITE_NAME, TRAIN_SUITE_NAME, eval_tasks, train_tasks
    from learning_layer.registry import genesis_policy, keygen
    from learning_layer.suite import freeze_suite

    store.init()
    print(f"store: {store.root.resolve()}")

    if store.key_path.exists():
        print(f"keys:  already present ({store.pub_path.read_text().strip()[:30]}...)")
    else:
        signer = keygen(store)
        print(f"keys:  generated Ed25519 signing key (fingerprint {signer.fingerprint})")

    eval_id = freeze_suite(store, EVAL_SUITE_NAME, eval_tasks())
    train_id = freeze_suite(store, TRAIN_SUITE_NAME, train_tasks())
    print(f"suite: {EVAL_SUITE_NAME} frozen at {eval_id[:23]}... ({len(eval_tasks())} tasks)")
    print(f"suite: {TRAIN_SUITE_NAME} frozen at {train_id[:23]}... ({len(train_tasks())} tasks)")

    if store.get_head() is None:
        policy_id = genesis_policy(store, MockCoder.model_id, BASE_PROMPT)
        store.set_head(policy_id)
        print(f"policy: genesis {policy_id[:23]}... (HEAD, base model {MockCoder.model_id})")
    else:
        print(f"policy: HEAD already set ({store.get_head()[:23]}...)")

    print("\nnext: layer run --cycles 4")
    return 0


def cmd_keygen(store: Store, args) -> int:
    from learning_layer.registry import keygen

    store.require()
    signer = keygen(store, force=args.force)
    print(f"generated signing key: {signer.public_key}")
    print(f"fingerprint: {signer.fingerprint}")
    return 0


def cmd_run(store: Store, args) -> int:
    from learning_layer.orchestrate import run_loop

    run_loop(
        store,
        args.agent,
        model_id=args.model,
        cycles=args.cycles,
        k=args.k,
        eval_suite_ref=args.eval_suite,
        train_suite_ref=args.train_suite,
        max_regressions=args.max_regressions,
        fresh_baseline=args.fresh_baseline,
        new_lineage=args.new_lineage,
    )
    return 0


def cmd_verify(store: Store, args) -> int:
    from learning_layer.registry import verify_store

    store.require()
    report = verify_store(store)
    for line in report["checks"]:
        print(f"  ok: {line}")
    for line in report["errors"]:
        print(f"FAIL: {line}")
    print(f"\nverify: {'OK' if report['ok'] else 'FAILED'} "
          f"({report['receipts']} receipts, {len(report['errors'])} error(s))")
    return 0 if report["ok"] else 1


def cmd_repro(store: Store, args) -> int:
    from learning_layer.repro import repro_receipt

    store.require()
    result = repro_receipt(store, args.receipt)
    print(f"receipt {result['seq']:06d} ({result['decision']}): {result['verdict']}")
    for side, info in result["sides"].items():
        print(f"  {side}: recorded band {info['recorded_band']} vs fresh {info['fresh_band']}"
              + (f" — mismatches: {', '.join(info['mismatched_tasks'])}" if info["mismatched_tasks"] else ""))
    return 0 if (result["match"] or not result["deterministic_agent"]) else 1


def cmd_report(store: Store, args) -> int:
    store.require()
    run_ids = store.run_ids()
    if not run_ids:
        print("no runs recorded yet — layer run")
        return 1
    run_id = args.run or run_ids[-1]
    path = store.root / "runs" / run_id / "report.md"
    if not path.exists():
        from learning_layer.report import render_report

        path.write_text(render_report(store, store.get_run(run_id)), encoding="utf-8")
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_streak(store: Store, args) -> int:
    from learning_layer.report import streak

    store.require()
    s = streak(store)
    print(f"runs recorded:         {s['runs_total']}")
    print(f"consecutive no-lift:   {s['consecutive_no_lift']} / {s['threshold']}")
    print("kill condition met:    " + ("YES — publish the null and pivot (see README falsifier)"
                                       if s["kill_condition_met"] else "no"))
    return 0


def cmd_emit(store: Store, args) -> int:
    from learning_layer.report import emit_skills

    store.require()
    text = emit_skills(store, args.format)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


def cmd_export_sft(store: Store, args) -> int:
    from learning_layer.extras import export_sft

    store.require()
    out = Path(args.out) if args.out else store.root / "sft" / "dataset.jsonl"
    count = export_sft(store, out)
    print(f"wrote {count} examples to {out}")
    return 0


def cmd_ingest(store: Store, args) -> int:
    store.require()
    if args.kind == "claude-code":
        from learning_layer.extras import ingest_claude_code

        episode_id = ingest_claude_code(store, args.path, label=args.label)
        print(f"ingested 1 episode: {episode_id}")
    else:
        from learning_layer.extras import ingest_cl_agent

        ids = ingest_cl_agent(store, args.path)
        print(f"ingested {len(ids)} episodes from {args.path}")
    return 0


def cmd_ls(store: Store, args) -> int:
    store.require()
    if args.kind == "receipts":
        for env in store.receipts():
            p = env["payload"]
            print(f"{p['seq']:06d}  cycle {p['cycle']}  {p['decision']:7}  "
                  f"{p['candidate']['skill_name']:24} {env['payload_hash'][:23]}...")
        return 0
    if args.kind == "runs":
        for run_id in store.run_ids():
            run = store.get_run(run_id)
            print(f"{run_id}  {run['agent']}  {run['promotions']}P/{run['rejections']}R/{run['skips']}S  "
                  f"{run['initial']['band'][1]}->{run['final']['band'][0]}/{run['initial']['total']}")
        return 0
    ids = store.list_ids(args.kind)
    shown = ids if args.kind != "episodes" or len(ids) <= 20 else ids[:20]
    for doc_id in shown:
        print(doc_id)
    if len(shown) < len(ids):
        print(f"... (+{len(ids) - len(shown)} more, {len(ids)} total)")
    return 0


def cmd_show(store: Store, args) -> int:
    store.require()
    if args.kind == "receipts":
        doc = store.receipts()[int(args.ref) - 1]
    elif args.kind == "runs":
        doc = store.get_run(args.ref)
    else:
        doc = store.get(args.kind, args.ref)
    print(json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


def cmd_lineage(store: Store, args) -> int:
    from learning_layer.registry import policy_lineage

    store.require()
    head = store.get_head()
    if not head:
        print("HEAD is unset")
        return 1
    for policy in policy_lineage(store, head):
        marker = " (HEAD)" if policy["policy_id"] == head else ""
        skills = policy["skills"]
        tail = f"skill #{len(skills)} added" if policy["parent"] else "genesis"
        print(f"{policy['policy_id'][:23]}...  {tail}  [{len(skills)} skill(s)]{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
