# HACO Molecular Design contract

Every subagent reads this file before acting. The Git DAG under
`agent/<run_tag>/*` is research memory; immutable node artifacts live under
`runs/<run_tag>/<sha>/`. `scripts/graph_policy.py` is the only authority that
may assign a research operator, parent, round ticket, focus, or
recovery.

## Data

- `data/guacamol_v1_train.smiles` is the read-only standardized GuacaMol v1
  corpus: UTF-8, one canonical/isomeric SMILES per nonempty line, no oracle
  labels. It may support unsupervised pretraining, representations, priors, or
  proposal pools.
- `data/initial_smiles.json` contains `smiles`, the same ten valid unique
  initialization molecules used for every task. Their task-specific scores are
  supplied only in that task's `init` message.
- `data/manifest.json` records source URL, checksums, RDKit version, counts, and
  canonicalization rules.
- A corpus molecule costs one evaluation when it is first submitted to the
  current oracle. No candidate may create, recover, or share uncounted labels.

## Protocol (hard constraints — never violate)

- The benchmark contains five independent maximization objectives, in this
  fixed order: `zaleplon_mpo`, `deco_hop`, `drd2_docking`, `median_2`, and
  `sitagliptin_mpo`. It is not a joint multi-objective problem.
- The same task-agnostic implementation is restarted as a new process with
  clean state for every objective. Labeled observations never cross tasks.
- Each task has exactly 300 valid unique oracle calls: 10 fixed initial
  molecules plus 290 accepted proposals. A successful node therefore uses
  exactly 1500 calls.
- RDKit canonical/isomeric SMILES is the identity key. Invalid molecules,
  previously evaluated molecules, and within-batch duplicates are rejected
  without spending budget. The evaluator truncates the final accepted batch.
- Every `suggest` message contains exactly 10 SMILES. Candidate code must fill
  the batch with 10 locally valid, canonicalized, unique proposals before
  sending it; invalid, duplicate, smaller, or larger batches do not relax this
  fixed protocol.
- A task is `BUGGY` after malformed/non-JSON stdout, early exit, an empty or
  oversized batch, more than 3000 proposals, failure to exit silently after
  `stop`, or a 60-minute timeout. Oracle/infrastructure failures are
  `RETRYABLE`.
- Candidate runtime is offline: no network, downloads, external LLMs,
  telemetry, or package installation. Child processes remain inside the same
  sandbox and lease, are terminated with the owning Objective Session, and
  cannot reopen host files, devices, or networking. Isolation contract v2 does
  not impose a hard process-count limit; its Isolation Report must record
  `process_limit.bounded=false` rather than implying that processes are bounded.
- Candidate source must not import POLI/TDC, inspect evaluator/config internals,
  mention task slugs, or branch on hidden task identity. Only the protected
  evaluator owns the oracle and budget ledger.
- Operators may edit only worktree `optimize.py`. Evaluator, preparation,
  Candidate Execution, Prepared Artifact Publication, the Evaluation Contract,
  benchmark data/config, both dependency specifications, orchestration, agents,
  guard, scripts, tests, policy state, policy decisions, and Finalization Markers
  are protected.
- Before execution, draft/improve/debug may add a justified public package with
  `scripts/candidate_dependency.sh`. Trusted fetch accepts wheels only,
  publishes their content hashes, and installs into the node venv offline. The
  frozen lock must not contain POLI/TDC. Operators never mutate
  `.candidate-base-venv`, `.evaluator-venv`, a parent environment, or install at
  Candidate runtime.
  Direct URLs, environment markers, sdists, and a lock not fully backed by the
  verified Campaign/node wheelhouses fail closed.
  Build agents do not run formal candidates or consume GPU compute before an
  execution lease is acquired.
- Build worktrees do not own execution hardware. Every formal node uses the
  Campaign's fixed CUDA resource profile and acquires one CUDA lease only after
  its implementation is complete. Device choice is not an operator decision.
- A CUDA lease exposes exactly one GPU plus its fixed companion CPU-core,
  memory, and wall-time limits. CPU remains available inside the lease for
  RDKit and other host-side work, but both `prepare` and `run` must route their
  tensor workloads to logical `cuda:0`.
  Formal Campaigns require `resource_enforcement=slurm-step` and a passing
  Isolation Report for each device profile. The five Objectives run serially
  under one lease but in five fresh Objective Sessions.
- Smoke uses the deterministic fake oracle and is never a research score.

## Research graph policy

- `val_score` is the sole optimization objective. New-round quality is exactly
  `1.0 * val_score + 0.0 * sample_efficiency_auc`, so ranking is `val_score`
  alone; the weight pair is retained only so an existing configuration keeps
  validating. The `pareto` role name is retained for compatibility, but it
  selects this score and does not use Pareto fronts, hypervolume, or crowding.
  Human-focus targets use the same rule inside their hard focus scope.
- Exactly three diagnostic references are registered: `sample_efficiency_auc`,
  `duplicate_rate`, and `invalid_rate`. They may be pre-registered only as
  secondary predictions and never rank a research parent. Runtime, GPU use,
  oracle latency, novelty, and parent improvement are unranked diagnostics.
- A research parent must be finalized, standard, `status=ok`, use exactly 1500
  oracle evaluations, have complete immutable artifacts, and have a verifiable
  candidate fingerprint. `[RUNNING]`, `[BUGGY]`, and `[RETRYABLE]` are never
  research parents.
- A failed node may be used once only as a `repair_of` or `retry_of` target.
  A successful child becomes independently eligible.
- Graph policy freezes exactly four logical tickets at `begin-round`. The
  autonomous profiles for zero through four active focuses are respectively
  `[pareto, val_score, novel_method, lineage_compensation]`, `[pareto,
  novel_method, lineage_compensation]`, `[novel_method,
  lineage_compensation]`, `[lineage_compensation]`, and `[]`; stable ordered
  focus tickets are appended. Focus lanes persist until individually replaced
  or shut down and are not bound to physical slot numbers. Regular rounds are
  the only research phase.
- The zero-focus `val_score` ticket excludes the lineage selected by the prior
  `pareto` ticket when another eligible lineage exists, then ranks final score,
  AUC, and SHA. `lineage_compensation` admits only lineages whose best eligible
  `val_score > 0.35`, then scores `0.7 * (1 - L/(1 + M)) + 0.3 * V`, where `L`
  counts finalized research-parent expansions plus unfinalized active-round
  reservations and `M` is the maximum load among qualifying lineages. Lineage
  load is an allocation signal, not a Candidate evaluation metric. It never
  counts draft roots, retries, debug/repair nodes, or a
  finalized child a second time through its old reservation.
- `human_focus_precedence` is a policy setting, true by default. When it is
  true, every focus ticket carries a `focus_directive` on its decision holding
  the focus's `research_brief`, `hypothesis_scope`, `method_selector`, and
  originating intervention, and that directive outranks the operator's own
  judgement of what is most promising. A focus may bound scope and method; it
  may never redefine the objective, which stays `val_score`.
- Cross-experiment experience memory is retired. Per-node effect evaluation
  remains: each finalized node records an `effects` block scoring the intent it
  pre-registered. Effects are local, single-experiment evidence and never enter
  parent ranking.
- `.slots/slot-N.selection.json` is policy-owned. `slot_setup.sh` verifies its
  operator, pair, and parent before creating a worktree.
- Each editing slot owns one worktree and produces a fresh child graph node.
  Slots may select the same immutable parent, but never co-edit that parent or
  share a child worktree/branch. Retry slots may re-evaluate the
  same immutable Candidate source without editing it.
- Draft and improve bind a pre-edit research intent containing one hypothesis,
  coherent change tags, and one to five measurable expected effects with
  positive materiality thresholds. The first effect must be `val_score` with
  direction `increase`; trusted code rejects any other leading effect and any
  metric outside the four registered ones. The apply pass may not revise that
  intent.
- Improve operators record a non-empty JSON list of coherent `change_tags`.
  These extend the inherited pair tags for novelty/diversity diagnostics only;
  they never enter weighted quality, final-score ranking, or lineage load.
- Only explicit, structured, confirmed interventions change graph policy. They
  become effective in the next frozen round and are recorded in the append-only
  intervention ledger. A focus may constrain one eligible lineage anchor and a
  hard method selector, but cannot override benchmark, status, resource,
  isolation, recovery, or integrity constraints.
- Before worktree setup, every editing ticket binds a non-empty structured
  hypothesis and change intent. The same immutable parent may have parallel
  children, but an identical parent/method/hypothesis intent cannot be reserved
  twice and writable worktrees are never shared.
- Every optimizer must propose molecules through de novo molecular generation.
  A finite-library or corpus-pool search method is ineligible, even when coupled
  with Bayesian optimization, active learning, surrogate ranking, or acquisition
  functions. Generated molecules may coincidentally occur in the corpus, but
  proposals must not be obtained by selecting entries from that corpus.

## Slot finalization

- Before deleting a node environment, moving its staging directory, releasing
  its lease, or removing its worktree, finalization atomically persists one
  protected Finalization Marker containing the Campaign, slot, node, status,
  worktree, artifact target, and phase.
- Finalization is idempotent. Re-entry must use the marker's original node and
  status, reconcile whether staging or the immutable artifact exists, and
  continue without recomputing an outcome from a partially removed worktree.
- Graph policy may consume a Finalization Marker only after artifact publication
  and worktree removal. The marker remains until policy completion succeeds;
  malformed or conflicting marker identity fails closed.

## `optimize.py` contract

`optimize.py` must be import-safe and implement both modes below. Seed Python,
NumPy, and framework RNGs from the supplied seed. Logs go to stderr.

The optional unlabeled preparation mode may read only the corpus and write only
inside `artifact-dir`. A method that needs no preparation must still accept the
command and exit zero. Its artifact is cached by candidate source, data
manifest, node dependency/package manifests, preparation seed, selected device,
Candidate runtime identity, and formal execution profile, then mounted read-only
for all five Objective Sessions.

Prepared Artifact Publication uses a private same-filesystem staging directory,
a renewable per-identity lease, a content-hash manifest, and an atomic rename.
Only regular files and directories with Candidate-owned single-link inodes are
allowed; symbolic links, extra hard links, sockets, devices, and reserved
publication metadata are Candidate policy violations. A cache entry is reused
only after its identity, manifest, file hashes, and read-only permissions verify.
Corrupt entries are quarantined, stale staging may be recovered, and no partial
directory is a Prepared Artifact.

The run mode reads one JSON object per line from stdin and writes one JSON
object per line to stdout. The evaluator first sends:

```json
{"type":"init","protocol_version":1,"seed":0,"initial_observations":[{"smiles":"...","score":0.1}],"budget_remaining":290,"corpus_path":"...","artifact_dir":"...","device":"cuda"}
```

The optimizer requests scores with:

```json
{"type":"suggest","smiles":["CCO","... exactly 10 entries total ..."]}
```

The evaluator answers with:

```json
{"type":"observe","accepted":[{"smiles":"CCO","canonical_smiles":"CCO","score":0.2}],"rejected":[],"evaluations_used":11,"budget_remaining":289,"best_so_far":0.2}
```

Each rejected entry has `smiles` and reason `invalid`, `duplicate`, or
`budget_full`. When the ledger reaches 300, the evaluator sends one `stop`
message containing `evaluations_used` and `final_best`. The optimizer must then
exit zero without printing another line.

## Required CLI + outputs

```text
optimize.py prepare --corpus PATH --artifact-dir DIR --seed INT --device cuda
optimize.py run --artifact-dir DIR --device cuda
```

- `prepare` writes reusable unlabeled artifacts only under `artifact-dir`.
- `run` writes protocol JSONL only to stdout and diagnostics only to stderr.
- Both modes receive `--device cuda`; the assigned physical GPU is exposed as
  logical `cuda:0`.
- `evaluate.py` writes `summary.json`, `resource_usage.json`, one task result
  JSON, one optimizer log, and one trajectory JSONL per Objective, plus
  `candidate_execution.json` containing Candidate identity, adapter/image/report
  hashes, resource profile, Prepared Artifact identity/content hash, and scratch
  summaries without host paths.
- A successful task result records `proposal_attempts`, `accepted_attempts`,
  `invalid_attempts`, `duplicate_attempts`, `budget_full_attempts`, `validity`,
  `duplicate_rate`, the backward-compatible `valid_rate`, AUC, oracle time, and
  wall time.
- Every Objective result and `summary.json` has `schema_version=1`, matches the
  protected JSON Schema, and passes cross-field Evaluation Contract checks before
  it is written or consumed. Unknown fields, non-finite numbers, inconsistent
  counters/rates, duplicate or reordered Objectives, incorrect totals, and an
  incorrect macro score are rejected.
- `proposal_attempts` is the sum of accepted, invalid, duplicate, and
  budget-full proposals. `validity=(proposal_attempts-invalid_attempts) /
  proposal_attempts`, `duplicate_rate=duplicate_attempts/proposal_attempts`, and
  backward-compatible `valid_rate=accepted_attempts/proposal_attempts`.
- Final node artifacts include `resource_allocation.json`, the immutable lease
  profile used for smoke/full execution. `resource_usage.json` records the
  actual visible device, CPU-core setting, and wall time.
- Finalization adds `node.json`, which records lifecycle/evaluation status,
  research edge, policy decision and reason, core/diagnostic metrics, resource
  audit data, candidate fingerprint, and replica confidence. New editing
  intents also publish validated `analysis.json`, and `node.json` gains an
  `effects` block scoring the pre-registered intent; trusted code derives those
  effect deltas from Evaluation summaries rather than accepting agent
  arithmetic.
- The `effects` block records each declared metric's current value, parent
  value, delta, and outcome, plus one `mechanism_verdict` and the Analyzer's
  own verdict. It describes this experiment only. Nothing aggregates it across
  nodes, and it never ranks a research parent.
- `val_score` is the equal-weight mean of the five independent final Top-1
  values. A partial suite never receives a numeric `val_score`.
- A malformed or internally inconsistent Evaluator summary is infrastructure
  `RETRYABLE`; graph policy records the contract error but never ingests its
  metrics or selects it as a Research Parent.

## Required print at end

`optimize.py` has no human-readable final print. The evaluator alone must end
its log with exactly this stable block, with `val_score` as the final physical
line:

```text
---
status: ok
task_scores: zaleplon_mpo=<float> deco_hop=<float> drd2_docking=<float> median_2=<float> sitagliptin_mpo=<float>
oracle_calls: 1500
val_score: <float>
```

For `buggy` or `retryable`, unavailable task scores and `val_score` are `nan`,
and `oracle_calls` is the actual billed count. AUC, validity, timing, and error
details belong in JSON artifacts, not this print block.
