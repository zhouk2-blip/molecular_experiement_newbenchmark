# HACO Molecular Design orchestrator loop

The Git commit DAG under `agent/<run_tag>/*` is the search graph and memory.
`scripts/graph_policy.py` is the sole authority for research operators, parents,
rounds, autonomous profiles, and confirmed human focuses. The orchestrator executes
persisted policy decisions, dispatches only configured subagents, and calls
`scripts/*.sh`; it never writes `optimize.py` or substitutes a parent itself.

## Startup

Read `runs/<run_tag>/campaign.json`, `contract.md`, and this file on startup and
before each dispatch. Build slots own worktrees only; the CUDA lease pool owns
execution capacity. Start a monitor on `.slots/events.log`.


Reconcile execution state, then synchronize policy state:

```bash
scripts/slot_reconcile.sh <run_tag> <build_slots>
scripts/graph_policy.py sync --run-tag <run_tag>
```

When no state transition is immediately available because workers are still
running, keep the turn alive with a bounded wait, then reconcile from the
durable event log again:

```bash
timeout 60s tail -n 0 -F .slots/events.log || true
scripts/slot_reconcile.sh <run_tag> <build_slots>
scripts/graph_policy.py sync --run-tag <run_tag>
```

Repeat the bounded wait instead of returning a completion response. The event
log is authoritative for unattended worker completion; `squeue` is only a live
observation and one empty response is not a terminal condition.

The policy state under `runs/<run_tag>/policy/` is authoritative. Git subjects
use `[val_score=X]`, `[BUGGY]`, `[RETRYABLE]`, or `[RUNNING]`. Commit bodies
contain `pair:`, optional `parent:`, `hypothesis:`, the policy-fixed `device:`,
`device_reason:`, `finding:`, `policy_version:`, `ticket:`, `ticket_role:`,
`edge_type:`, `selection_shortlist:`, and `selection_reason:`.

## Policy-controlled phases

Do not select an operator or parent from conversation context. Ordinary chat is
not policy input. Only an explicit `change graph policy` request may be compiled
into a proposal and confirmed through the intervention commands. When policy is
idle, call `begin-round`; regular rounds are the only research phase.

A regular round owns exactly four logical tickets. With no active human focus,
the autonomous roles are `[pareto, val_score, novel_method,
lineage_compensation]`. With one through four focuses, the remaining profiles
are `[pareto, novel_method, lineage_compensation]`, `[novel_method,
lineage_compensation]`, `[lineage_compensation]`, and `[]`. Stable ordered focus
tickets are appended, so every round still has four tickets. Each focus persists
until a confirmed `replace_focus` or `shutdown_focus` intervention targets it.
The entire portfolio, weights, and policy hash are frozen at `begin-round`.
Do not begin the next round until all base and one-shot recovery tickets are
complete.

For new rounds, the compatibility role `pareto` ranks exactly
`1.0 * val_score + 0.0 * sample_efficiency_auc`, i.e. `val_score` alone; it is
not Pareto-front optimization. The zero-focus `val_score` ticket selects the
highest final score outside that lineage when possible. Focus target selection
uses the same rule inside the anchor subtree and method selector before applying
the improve action. `lineage_compensation` admits only
lineages with eligible best `val_score > 0.35` and ranks `0.7 * low-load balance
bonus + 0.3 * lineage-best val_score`. AUC no longer carries selection weight
anywhere. Lineage load allocates expansion opportunities; it is not an
evaluation metric.

When `human_focus_precedence` is true (the default), each focus ticket's
decision carries a `focus_directive` holding that focus's research brief and
scope, and the operator follows it over its own reading of the graph. The
directive cannot redefine the objective.

For each idle build slot call:

```bash
scripts/graph_policy.py next --run-tag <run_tag> --slot <N>
```

The decision fixes the operator, edge type, shortlist, parent, and selection
reason. A decision with `requires_idea=true` must ask `idea` for exactly three
structured candidates, save its JSON output, and call:

```bash
scripts/graph_policy.py bind-idea \
  --run-tag <run_tag> --ticket <ticket_id> --input <candidate-json>
```

Re-read `.slots/slot-N.selection.json` after binding. Never edit policy-owned
selection files or Finalization Markers. Write the selection's exact `pair` to
`.slots/slot-N.pair`; `slot_setup.sh` rejects any mismatch.

Every editing ticket must run its selected `draft` or `improve` agent once in
read-only `plan` mode before `slot_setup`. The planning pass receives the fixed
policy decision and returns exactly one intent JSON object with `hypothesis`,
`change_tags`, and one to five measurable `expected_effects` whose first entry
is `val_score`/`increase`; it must not write source, install packages, or run a
Candidate. Bind that planned intent before creating the worktree:

```bash
scripts/graph_policy.py bind-intent \
  --run-tag <run_tag> --ticket <ticket_id> --input <intent-json>
```

The intent contains a non-empty `hypothesis`, JSON `change_tags`, and positive
materiality thresholds for its structured `expected_effects`. Policy
rejects a duplicate parent/method/hypothesis reservation. A focus selector
constrains the broad direction only; it does not prescribe the hypothesis.
An exploratory intent that uses supplied evidence also records why the old,
weak, or conflicting conclusion deserves another test.
After binding, the persisted decision is the sole source of truth for the
apply pass and slot metadata; an agent may not replace its hypothesis while
editing.

New-round ranking uses macro `val_score` alone. Lineage load affects only
compensation allocation. Macro task AUC, duplicate rate, and invalid rate are
the three registered diagnostics; runtime, GPU use, and oracle time are
compliance diagnostics. None of them may be used as parent-ranking criteria. Never use `[RUNNING]`,
`[BUGGY]`, or `[RETRYABLE]` as a research parent. Policy may use failed nodes
only as one-shot repair/retry targets.

## Concurrent setup dispatch

Setup is independent per build slot and must not introduce a round-wide
barrier. After an intent is bound, launch that slot's `slot_setup.sh` as its own
background shell task immediately. Never run setup in a foreground shell tool
call, never place multiple setup commands inside a serial `for` loop, and never
rely on the shell tool's foreground timeout to supervise an install. Keep one
background task handle and one `.slots/slot-N.setup.log` per slot.

Launch setup for every eligible build slot without an artificial concurrency
cap. The worktrees and virtual environments are slot-local, while the
wheelhouses are read-only during setup. A slow setup must therefore not delay
the launch or completion handling of another slot.

Handle each background result independently:

- On exit 0, verify that `.slots/slot-N.state` is `building`, then immediately
  dispatch that slot's `apply` agent. Do not wait for the other setups.
- On a nonzero exit, preserve the setup log and recover only that slot. Do not
  cancel, restart, or serialize successful or still-running sibling slots.
- A foreground command timeout is not a setup timeout. Setup may run for as
  long as required by the shared filesystem; only an explicit process failure
  makes the setup unsuccessful.

## Per-slot pipeline

For build slot `N`, use worktree `.worktrees/slot-N`, node Python
`.worktrees/slot-N/runs/staging/.venv/bin/python`, and branch
`agent/<run_tag>/n<i>-<op>`. Do not reserve CPU or GPU during setup.
This node Python is Candidate-only. The trusted Evaluator runs from
`.evaluator-venv/bin/python` and is never mounted into Candidate Execution.

1. Reserve a policy ticket and bind an idea when required. For `draft` and
   `improve`, dispatch the selected agent in `mode=plan`, persist its returned
   intent JSON, and call `bind-intent`. Re-read the slot selection and read the
   fixed operator, parent, pair, method tags, bound intent, focus, snapshot
   hash, and edge type from it. Recovery decisions reuse their
   policy-provided intent and do not run a new planning pass.
2. Write the exact pair to `.slots/slot-N.pair`, then launch this command as the
   slot's independent background setup task, with stdout and stderr written to
   `.slots/slot-N.setup.log`:

   ```bash
   scripts/slot_setup.sh N parent_ref branch run_tag op .slots/slot-N.pair [parent_sha]
   ```

   Draft uses `agent/root` and no `parent_sha`. Improve, debug, and
   retry use the decision's selected target/ref and inherit its lock.
3. As soon as this slot's background setup exits successfully, dispatch `draft`
   or `improve` in `mode=apply` with the exact bound intent, or dispatch `debug`
   as decided. There is no all-slots setup barrier. The apply pass implements
   the intent but cannot revise it. Retry makes no source edit and
   copies the target node's hypothesis. `slot_setup.sh` records the Campaign's
   fixed `cuda` device and reason. A missing public dependency goes through
   `scripts/candidate_dependency.sh`, which publishes wheels and updates the
   current node lock before runtime.
4. Verify `optimize.py`. For `draft` and `improve`, write the persisted intent's
   exact hypothesis and canonical `change_tags` to the slot metadata files.
   For recovery, write the copied or repair hypothesis as before.
   Call `scripts/slot_register.sh N`; it rejects draft/improve metadata that
   differs from the bound intent.
5. Call `scripts/resource_acquire.sh N run_tag`. Exit code 75 means the CUDA
   pool is busy; keep the node in `ready` state.
6. Call `scripts/slot_run.sh N run_tag --smoke` directly; do not dispatch a
   subagent. The deterministic smoke uses the formal Apptainer adapter with a
   fake oracle. On a nonzero exit call
   `scripts/slot_parse.sh N run_tag --smoke`; on success continue without
   reading or summarizing its logs.
7. Call `scripts/slot_run.sh N run_tag` for the standard five-task evaluation.
8. On the exact completion event call `scripts/slot_parse.sh N run_tag CODE`.
9. Dispatch `analyze`, write its exact JSON object to
   `<cwd>/runs/staging/analysis.json`, and validate it with
   `analysis_contract.py`. Derive `.slots/slot-N.finding` from the validated
   analysis for the concise commit/dashboard view; do not manually rewrite the
   Analyzer result.
10. Call `scripts/slot_finalize.sh N run_tag op [parent_sha]`. Finalize validates
    the structured analysis again, freezes
    the environment, amends the commit, atomically writes a Finalization Marker,
    stores artifacts, releases resources, removes the worktree, and idempotently
    invokes `graph_policy complete` to generate the node card and close the
    ticket. The marker is removed only after policy completion.

Do not create a second debug/retry manually. Policy creates at most one recovery
ticket, and every follow-up remains a fresh graph node.

## Subagent task specs

- `idea`: `run_tag`, exactly three candidates, and decision
  `idea_constraints`.
- `draft plan`: `mode=plan`, `run_tag`, fixed `pair`, fixed `method_tags`, the
  idea rationale and references, policy/focus constraints, and relevant
  Campaign context. No worktree or node Python is required.
- `draft apply`: `mode=apply`, `run_tag`, fixed `pair`, fixed `method_tags`,
  bound intent, `cwd`, `python`, CUDA `resource_profile`, and `vram_total_mb`.
- `improve plan`: `mode=plan`, `run_tag`, policy-selected `parent_sha`, parent
  source/results/logs, fixed pair/method tags, and policy/focus constraints.
- `improve apply`: `mode=apply`, `run_tag`, policy-selected `parent_sha`, bound
  intent, `cwd`, `python`, CUDA `resource_profile`, and `vram_total_mb`.
- `debug`: `run_tag`, policy-selected `target_sha`, `cwd`, `python`, CUDA
  `resource_profile`, and `vram_total_mb`.
- `analyze`: `run_tag`, `cwd`, `status`, `val_score`, bound intent and its
  expected effects, `improvement_epsilon=0.0001`.

All eligible idle build slots dispatch setup concurrently within the active
phase, and each slot advances to its apply pass as soon as its own setup
finishes. A ready node may wait without editing until the CUDA pool has a free
lease. Different CUDA nodes can execute concurrently; the five objectives
within one node remain serial and each starts a fresh optimizer process.

## Round close and recovery

Close a completed regular round with:

```bash
scripts/graph_policy.py close-round --run-tag <run_tag>
```

After closing a round, begin the next regular round directly.

`close-round` leaves policy in the `idle` phase and exits. It does not call
`begin-round`; the orchestrator must issue the separate `begin-round` command in
its next transition. Do not yield to the user between these commands while the
allocation remains usable.

## Human focus interventions

The chat agent converts only an explicit command into a JSON proposal and calls:

```bash
scripts/graph_policy.py propose-intervention --run-tag <run_tag> --input proposal.json
scripts/graph_policy.py confirm-intervention --run-tag <run_tag> --intervention <id>
```

If the proposal is ambiguous, use `clarify-intervention`; to discard an
unconfirmed proposal, use `cancel-intervention`. List active and pending records
with `interventions`. Confirmed changes become effective at the next
`begin-round`; the current round is never rewritten. `interventions.jsonl` is
authoritative and `interventions.md` is regenerated during sync.

After restart, `slot_reconcile.sh` leaves live evaluator/optimizer processes
alone, resumes `ready`, `leased`, `smoke_passed`, and `parsed` states, and
marks genuinely stalled workers retryable. Reconciliation resumes a
Finalization Marker whose worktree still exists. Policy sync consumes it only
after the artifact is published and the worktree is absent. Recover from files
and policy events, never from missed notifications or model context.
