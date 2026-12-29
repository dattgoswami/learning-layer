# learning-layer

**An improvement loop for deployed coding agents**: episode capture → replay → skill distillation → eval-gated promotion. Every promotion decision is a **signed, hash-chained receipt** that anyone can re-verify and re-execute.

Most agents forget everything between runs. This tool keeps what happened, turns repeated failures into candidate skills, and only keeps a skill if it measurably helps on a frozen test suite.

```
             ┌──────────────────────────────────────────────────────┐
             │                                                      │
  deployed   ▼        episodes           candidate skills          │
  agent ──▶ capture ──────────▶ distill ────────────▶ eval gate ────┤
             ▲                 (rule-based v1)      (variance band) │
             │                                          │           │
             │              PROMOTE ──▶ signed receipt ─┤           │
             └── promoted policy ◀──────                └─ REJECT ──▶ signed receipt
                 (base prompt + skills)                    (equally published)
```

Zero runtime dependencies — everything is Python standard library, including RFC 8785 canonicalization and Ed25519 signing.

## 60-second demo

```bash
pip install learning-layer            # or put `uvx --from learning-layer` before each command
layer init                            # store + signing key + frozen suites + genesis policy
layer run --cycles 4
layer verify
layer report
```

(From a checkout, `python3 -m learning_layer` is the same command with nothing installed.)

What you will see — a full roguelike run against a frozen 12-task eval suite:

```
baseline band [7,7]/12 (width 0 — deterministic)
cycle 1: empty-input-guard    [empty-input]     [7,7]  -> [8,8]    => PROMOTE (receipt 000001)
cycle 2: boundary-off-by-one  [off-by-one]      [8,8]  -> [10,10]  => PROMOTE (receipt 000002)
cycle 3: unicode-decode-hygiene [unicode-decode] [10,10] -> [10,10] => REJECT  (receipt 000003)
cycle 4: docstring-first      [style-docstring] [10,10] -> [10,10] => REJECT  (receipt 000004)
done: 2 PROMOTE / 2 REJECT — 7/12 -> 10/12
```

The two REJECTs are the point. Cycle 3's skill is *plausible and wrong* — the distiller correctly clustered the unicode failures but hypothesized the wrong fix (decode hygiene instead of NFC normalization), and the gate killed it. Cycle 4's skill is superstition (add docstrings), and the gate killed that too. Distillers produce plausible junk; **the gate is what makes the loop safe**.

## What the demo does and does not prove — read this first

The demo agent is a **deterministic frozen-model simulator** (`agents/mock.py`). The evals are real (generated code actually executes against hidden tests in an isolated interpreter), the statistics are real, the receipts are real — but the "model" is a simulator whose blind spots are scripted. The demo proves the **harness**: capture → distill → gate → receipt → verify → repro, end to end, with band width 0.

It is **not evidence that a real model improves**. That claim requires a real harness on a frozen suite:

```bash
export ANTHROPIC_API_KEY=...        # or `ant auth login`
pip install 'learning-layer[claude]'
layer run --agent claude --cycles 4 --k 3 --fresh-baseline --new-lineage
```

The Claude adapter pins a frozen model id into every receipt (default `claude-opus-4-8`). Current Opus models accept no sampling parameters, so replicate variance is real — which is exactly why the gate demands the candidate's *worst* replicate beat the baseline's *best* before promoting. Use `--fresh-baseline` with stochastic agents (see winner's curse, `docs/DESIGN.md`). Episodes record token usage, so you can work out the cost.

> **Generated code runs on your machine.** The checker uses a separate Python process with a timeout, which is isolation, not a security sandbox. Use a container when running a real model.

## The gate

An evaluation is k **calibration replicates** of a frozen suite under one policy. The band is `[min, max]` of replicate pass counts. A candidate is promoted iff:

1. `candidate.band_min > baseline.band_max` — strictly outside the variance band, so noise can never promote, and
2. zero regressions (default): any task that passed every baseline replicate must pass every candidate replicate.

Both PROMOTE and REJECT produce receipts. An exact McNemar p-value is *reported* in each receipt for transparency but never gates — a 12-task suite is not powered for significance, and pretending otherwise is the theater this project exists to avoid.

## Receipts: the trust layer

Each gate decision is canonicalized with **RFC 8785 (JCS)**, hashed with SHA-256, signed with **Ed25519**, and chained to the previous receipt's payload hash. All metrics inside receipts are integers (counts, basis points, ppm) so hashing never touches float formatting. Every episode, skill, policy, and suite is content-addressed by the SHA-256 of its canonical form.

```bash
layer verify              # re-hash every document; verify every signature + chain link
layer repro --receipt 2   # clean-slate re-execution of that gate decision, compared task by task
```

Flip one integer anywhere in a receipt and `layer verify` fails with a nonzero exit code. For a deterministic agent, `layer repro` must reproduce the receipt exactly; the end-to-end test asserts it.

**What a receipt proves:** the artifact hasn't been altered, who signed it, and in what order decisions happened. **What it does not prove:** that the computation was performed honestly in the first place. That gap is closed the way run-1 closed it — publish everything and let others re-execute (`layer repro` is one command).

## Deploying what was learned

Promoted skills are prompt-layer artifacts — deployable to stateless agents today:

```bash
layer emit                          # paste-ready markdown block for CLAUDE.md / system prompts
layer emit --format json            # structured, for programmatic injection
layer export-sft                    # completed episodes as chat-format JSONL (MLX-LM compatible)
```

`emit` ships only the promoted lineage; rejected skills never deploy. `export-sft` is the model-distillation half of the layer: skills deploy now, datasets accumulate for when you have weight access.

## Capturing from deployed agents

Your deployed agents already generate episodes; they just aren't being kept.

```bash
layer ingest claude-code ~/.claude/projects/<project>/<session>.jsonl
layer ingest cl-agent path/to/episodes.jsonl        # run-1 (cl_layer) format
```

Ingested transcripts become content-addressed episodes in the same store — the raw material for suite construction and distillation over an agent you don't control.

## The kill condition

This tool tracks its own falsifier:

```bash
layer streak
```

If **three consecutive runs across different harnesses show no lift outside the variance band**, the thesis ("deployed agents can be made to improve through an eval-gated loop") is wrong in its current form. The receipts, suites and verification are still useful on their own. Rejected skill categories persist across runs (they are receipted), so a saturated lineage produces SKIP cycles, the streak counts up honestly, and the tracker cannot be gamed by re-running the same win.

## Lineage

This generalizes the loop that ran in [**cl-agent**](https://github.com/dattgoswami/cl-agent) (release `cl-exp-v1`, called run-1 below and in the docs): 14/24 → 16/24 on a frozen FastAPI suite with one real gate rejection, calibration-replicate variance band of width 0, and a clean-slate reproduction — plus `cl_layer`'s four pillars (capture / replay / distillation / evaluation) and its episode vocabulary. Run-1 used shell scripts and checksums. Here the gate is a library, the audit trail is cryptographic, and the whole loop is one command.

## Repository layout

```
learning_layer/
  jcs.py           RFC 8785 canonical JSON (incl. ECMAScript number serialization)
  signing.py       Ed25519 (pure-python RFC 8032 + small-order rejection; `cryptography` optional)
  store.py         content-addressed document store, receipt sequence, policy HEAD
  checker.py       isolated-subprocess test execution with structured failure evidence
  suite.py         frozen, content-addressed task suites
  demo_tasks.py    12-task eval suite + 10-task training pool (chr()-composed unicode data)
  agents/          mock frozen-model simulator + Claude adapter
  capture.py       episodes + k-replicate evaluation
  distill.py       deterministic failure-cluster mining -> one candidate skill per cycle
  stats.py         variance band, conservative flip table, exact McNemar (integer metrics)
  gate.py          variance-band-strict promotion rule
  registry.py      policies, signed receipt chain, full-store verification
  orchestrate.py   the roguelike run
  report.py        run reports, kill-condition tracker, skill emit
  repro.py         clean-slate receipt re-execution
  extras.py        SFT export, claude-code / cl-agent transcript ingestion
  cli.py           the `layer` command
tests/             58 tests incl. an end-to-end run asserting the canonical arc
docs/DESIGN.md     schemas, gate math, threat model, winner's curse, label hygiene
```

Run tests: `python3 -m unittest discover -s tests`

## Status

Early, version 0.1.0. The full loop is tested with the simulated agent. The Claude adapter exists, but no real-model results are published here yet.

## License

[MIT](https://github.com/dattgoswami/learning-layer/blob/main/LICENSE)
