# learning-layer — design notes

Engineering rationale for the decisions that aren't obvious from the code.
Companion to the README; read that first.

## 1. Data model

Everything is a JSON document, content-addressed by the SHA-256 of its
RFC 8785 (JCS) canonical form minus its own id field. IDs are
`sha256:<hex>`; the file name is the hex. Consequences:

- identical content deduplicates (freezing the same suite twice yields the
  same id on any machine — suite ids are portable claims, not local names);
- any mutation is detectable by re-hashing (`layer verify` does this for
  every document, every time);
- references between documents (receipt → policy → skill → episodes) form a
  verifiable DAG.

| kind | schema | id derived from |
|---|---|---|
| episode | `episode/v1` | full raw evidence: steps, checker outcome, usage, timestamps |
| skill | `skill/v1` | name, category, text, origin, provenance (episode ids + support) |
| policy | `policy/v1` | base model + base prompt + ordered skill ids + parent (no timestamps — genesis is deterministic) |
| suite | `suite/v1` | name + full task list incl. hidden cases |
| receipt | `receipt/v1` | everything the gate saw and decided (below) |

Receipts are *ordered* (`receipts/000001.json`, …) rather than
content-addressed by name, because their integrity comes from payload hash +
signature + `prev` link — a minimal transparency log. The envelope
(`receipt-envelope/v1`) carries payload, payload hash, public key, key
fingerprint, signing backend, and signature over the JCS bytes of the payload.

Numbers inside receipts are integers only — counts, basis points, ppm. JCS
float serialization is implemented and tested (ECMAScript `Number::toString`),
but signed artifacts should not depend on float formatting subtleties.

## 2. The gate, formally

An **evaluation** of policy π is k replicates of the frozen suite S:
pass counts `p_1..p_k`, band `B(π) = [min p_i, max p_i]`, and per-task
verdict vectors.

**variance-band-strict** promotes candidate c over baseline b iff:

1. `min(c) > max(b)` — the candidate's worst replicate strictly beats the
   baseline's best. Noise can never promote: any overlap of the bands is a
   REJECT. With a deterministic agent the band has width 0 and this reduces
   to `c > b` (run-1's shape).
2. `|regressions| ≤ max_regressions` (default 0), where a task counts as a
   **regression** if it passed *every* baseline replicate and failed *any*
   candidate replicate — conservative in the protective direction. A task
   counts as **fixed** only if it failed every baseline replicate and passed
   every candidate replicate — conservative in the credit direction. (Run-1's
   gate had the same veto: its cycle-2 rejection was `legacy_regression >
   threshold 0`.)

**McNemar is reported, never gating.** Each receipt carries the two-sided
exact binomial p over discordant tasks (in ppm). On a 12-task suite even a
perfect 2-fix cycle gives p = 0.5; you need ≥ 5 one-directional discordant
tasks to reach p < 0.05. The honest instruments at demo scale are the band
rule plus exact repro — statistical significance arrives with bigger suites,
and the receipt format already carries what's needed to compute it.

**Sequential testing caveat.** Running N cycles against one frozen suite is N
looks at the same benchmark; with a stochastic agent, band-overlap REJECTs
control this poorly if k is small. Mitigations, in order: raise k, use
`--fresh-baseline`, and treat any promoted lineage as provisional until it
reproduces on a *second* frozen suite (the run-2 design).

## 3. Winner's curse and `--fresh-baseline`

Default: a promoted candidate's evaluation becomes the next cycle's baseline
(free, and exact for deterministic agents). For stochastic agents this is
biased: promotion selects for candidates whose replicates ran lucky, so the
carried baseline overstates the true rate and the *next* gate is harder than
intended (bias is conservative here, but it compounds and distorts reported
lift). `--fresh-baseline` re-evaluates the incumbent every cycle. Receipts
record which mode produced them (`baseline.carried_from_prior_cycle`).

## 4. Trust model

**What a receipt chain proves**
- integrity: any byte change in a payload breaks its hash and signature;
- authorship: signatures verify against the published key (fingerprint in
  every envelope);
- order: each payload commits to the previous payload's hash, so decisions
  can't be reordered or deleted without detection;
- completeness of reference: every cited suite/policy/skill must exist in the
  store and re-hash correctly (`layer verify` checks the closure).

**What it does not prove**
- that the signer ran the computation honestly (a dishonest operator can sign
  fabricated replicates);
- that the suite wasn't chosen after peeking at results.

The mitigations are procedural, exactly as in run-1: publish the store
(episodes are the raw evidence), freeze the suite id *before* the run and cite
it, and make re-execution trivial (`layer repro --receipt N` re-runs the gate
from the store and diffs per-task results — the test suite asserts exact match
for deterministic agents). A future registry could add third-party
countersignatures: independent parties re-execute and co-sign the same payload
hash, converting "trust me" into "at least one of us is honest."

**Ed25519 notes.** Pure-python RFC 8032 is the default backend (zero deps);
`cryptography` is used automatically when installed. The verifier rejects
small-order A/R points (the all-zeros-key forgery family that raw RFC 8032
verification accepts) — this is test-covered. Signing is deterministic, so
re-signing an identical payload yields an identical envelope. Keys are local
files (0600); rotation = new key + note in the run report; the registry
roadmap moves keys into real custody.

## 5. Label hygiene (why the distiller must be blind)

Suite tasks carry a `category` field consumed by the **mock agent** (its
scripted competence table) and by reports. The distiller never reads it — it
sees only checker evidence: failing args reprs, expected/got reprs, exception
names. This is enforced by module boundaries (`distill.py` imports nothing
from `suite.py`/`demo_tasks.py`) and by design review: a distiller that reads
labels is an answer key, not a learner.

The unicode cluster is a deliberate demonstration that the evidence
underdetermines the fix: the failures (non-ASCII inputs, off-by-one-looking
counts) support both "decode bytes properly" and "normalize to NFC." v1
proposes the former; the mock requires the latter; the gate REJECTs. That is
the everyday failure mode of real distillation — plausible lessons that don't
generalize — reproduced deterministically so the gate's value is visible.

## 6. Determinism and repro semantics

- The mock agent, checker, distiller, and gate are fully deterministic; the
  only nondeterminism in a mock run is timestamps and wall-clock usage, which
  live in episodes (content-addressed, so unique ids) but never in receipt
  decision fields.
- `layer repro` re-executes an evaluation *without writing anything* and
  compares bands and per-task vectors against the receipt. Deterministic
  agent ⇒ exact match required (exit 1 otherwise). Stochastic agent ⇒ the
  comparison is printed but not asserted; band overlap is what to look at.
- Unicode test data in `demo_tasks.py` is built with `chr()` composition in
  pure-ASCII source, because the NFC/NFD distinction *is* the test and no
  editor or transport layer can be allowed to renormalize it silently.

## 7. Checker isolation (and its limits)

Candidate code runs in a separate interpreter with `-I` (no site-packages, no
env hooks, no cwd on `sys.path`) and a hard timeout; results come back over a
marker line, so stray prints can't corrupt parsing; bool/int equality
confusion is caught explicitly. This is honest *isolation*, not a security
*sandbox* — mock-generated code is trusted by construction, and Claude-written
functions here are single pure functions. Before pointing the loop at
arbitrary repos or untrusted models, checker execution moves into a real
sandbox (container/jail); the interface (`run_checks`) already isolates that
decision to one module.

## 8. Distiller v2 and harness adapters

v1 distillation is three transparent rules + a fallback, which is the point at
demo scale (auditable, deterministic, and capable of being wrong in an
instructive way). v2 is an LLM distiller behind the same interface —
`distill(episodes, excluded) -> at most one candidate skill` — with the gate
unchanged: nothing about promotion trusts the distiller. The same boundary
holds for harness adapters: anything that can produce episode documents
(cl_layer's Codex adapter, aider/openhands/swe-agent adapters, `layer ingest`)
can feed the loop; the gate only consumes evaluations of a frozen suite.

## 9. Relationship to cl-layer (run-1)

cl_layer's four pillars map directly: episode capture → `capture.py` +
`ingest`; replay → the content-addressed episode store (query-by-load today;
buffer semantics when needed); distillation → `distill.py` (same
rule-based-first doctrine); evaluation → `stats.py`/`gate.py`. What this
package adds is the part run-1 did with shell scripts and a checksums file:
promotion as a protocol object, the cryptographic audit trail, one-command
verification and repro, and the run/report/streak layer that turns each cycle
into a publishable artifact.
