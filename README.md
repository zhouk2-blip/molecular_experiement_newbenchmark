# HACO Molecular Design

A CUDA-leased HACO loop for five independent POLI/PMO molecular-optimization
tasks: `zaleplon_mpo`, `deco_hop`, `drd2_docking`, `median_2`, and
`sitagliptin_mpo`.

One candidate implementation is restarted from clean state on every task. Each
task receives the same 10 initial SMILES and 290 further valid unique proposals.
The node score is:

```text
val_score = mean(five independent final Top-1 scores)
```

## HACO execution model

This repository follows HACO-main's native isolation model:

- bootstrap creates one CUDA-capable `.base-venv` and freezes `base.lock`;
- build slots create candidate worktrees without reserving execution hardware;
- formal execution capacity lives in one atomic CUDA lease pool;
- every candidate gets a newly reconstructed node venv;
- draft nodes inherit `base.lock`; improve/debug nodes inherit their parent's
  `requirements.lock`;
- agents may extend only that node venv before execution;
- finalization freezes the node lock, stores allocation/usage artifacts,
  releases the lease, and removes the temporary worktree/venv.

Device choice is not delegated to an agent. Every ready build waits for one
CUDA lease, which provides one distinct GPU plus fixed companion CPU and memory
limits. Within one candidate, `optimize.py prepare` runs once and the five
objectives run serially under that profile. RDKit and POLI oracles remain
CPU-side inside the CUDA allocation.

## Important files

```text
prepare.py             deterministic GuacaMol data preparation
evaluate.py            POLI factory, protocol, budget ledger, final score
benchmark_tasks.json   protected hard-five benchmark definition
requirements.txt       one protected base dependency specification
contract.md            data, protocol, optimize.py and output contract
program.md             Claude Code orchestrator loop
scripts/graph_policy.py deterministic weighted/lineage selection, feedback, focus
smiles_method.md       intentionally empty, professor-owned novelty boundary
.claude/agents/        idea, draft, improve, debug, analyze
scripts/               HACO slot lifecycle and MSI submission
tests/                 fake-oracle and resource-lease tests
```

The evaluator creates every real objective through POLI's unified API:

```python
problem = poli.create(
    task_name,
    seed=0,
    evaluation_budget=300,
    batch_size=None,
    parallelize=False,
    string_representation="SMILES",
)
oracle = problem.black_box
```

## Local development

A Mac or CPU machine can run static checks and the deterministic fake-oracle
suite using any Python environment that has NumPy, RDKit, and POLI importable:

```bash
python -m unittest discover -s tests -v
```

Formal campaign bootstrap intentionally fails without CUDA, `nvidia-smi`, and
`uv`. Do not run a formal campaign on a login node.

## MSI bootstrap and launch

Request an interactive MSI GPU node, then initialize the campaign from the
repository's clean `agent/root` branch:

```bash
scripts/bootstrap.sh run_tag=my-run gpus=all
```

The default creates one CUDA token and one build slot per selected GPU:

```bash
scripts/bootstrap.sh \
  run_tag=my-run \
  gpus=all \
  build_slots=auto \
  slot_cpu_cores=1 \
  slot_memory_mb=12000 \
  resource_enforcement=slurm-step \
  candidate_image=/path/to/candidate.sif \
  isolation_report_cuda=/path/to/cuda-isolation-report.json
```

`slurm-step` uses an exclusive nested `srun` to enforce each lease's CPU,
memory, and one-GPU limits. `TORCH_INDEX_URL` may override the CUDA PyTorch index.
Each full node also has a seven-hour outer timeout inside the twelve-hour Slurm
request, so a stuck oracle is recorded as retryable before allocation expiry.

In the same compute allocation, start a persistent tmux session and Claude Code:

```bash
tmux new -s haco-molecular
claude --dangerously-skip-permissions
```

Send Claude Code one instruction:

```text
You are the orchestrator of the HACO molecular-design campaign run_tag=my-run.
Read program.md, then run the loop.
```

The guard remains active under bypass mode. Claude then continuously executes:

```text
graph_policy next/bind-idea → slot_setup verify
     → draft/improve/debug/validate → fixed CUDA record
     → resource_acquire → direct smoke check → slot_run → slot_parse
     → resource_release → analyze → slot_finalize → graph_policy complete
```

## Graph-policy rounds

Bootstrap initializes `runs/<run_tag>/policy/`. Weighted-quality selection uses
`1.0 * val_score + 0.0 * sample_efficiency_auc`, so ranking is final `val_score`
alone; the separate final-score lane also uses pure `val_score`. AUC, runtime,
GPU use, and oracle latency remain compliance diagnostics and never rank
parents.

Start a four-ticket regular round with:

```bash
scripts/graph_policy.py begin-round --run-tag my-run
scripts/graph_policy.py next --run-tag my-run --slot 0
```

Draft decisions require exactly three structured idea candidates followed by
`bind-idea`. `slot_setup.sh` then verifies the persisted operator, pair, and
parent. Close the round only after all base and one-shot recovery tickets are
complete:

```bash
scripts/graph_policy.py close-round --run-tag my-run
```

Graph policy always uses four logical tickets. With zero through four human
focuses, the autonomous profiles are `[pareto, val_score, novel_method,
lineage_compensation]`, `[pareto, novel_method, lineage_compensation]`,
`[novel_method, lineage_compensation]`, `[lineage_compensation]`, and `[]`.
Stable ordered focus tickets fill the remaining capacity. Use `replace_focus`
to change one focus or `shutdown_focus` to restore autonomous capacity in a
subsequent frozen round.

For new rounds, `pareto` is a compatibility role name for
`1.0 * val_score + 0.0 * sample_efficiency_auc`, not Pareto-front optimization.
The zero-focus
`val_score` ticket prefers the best final score outside the lineage selected by
`pareto`. Human-focus targets use the same weighted quality inside their
anchor and method-selector scope. `lineage_compensation` requires lineage-best
`val_score > 0.35` and combines 70% low-load compensation with 30% lineage-best
final score. AUC therefore carries no selection weight anywhere. Lineage
load is an allocation signal, not an evaluation metric.

Policy state is event-sourced and restart-safe. `slot_reconcile.sh` calls
`graph_policy sync`, which refreshes node cards and completes any finalized
marker left by a crash.

Editing agents first plan and bind a structured research intent, then apply it
without changing the hypothesis. Every intent must lead with `val_score`, the
sole optimization objective; `sample_efficiency_auc`, `duplicate_rate`, and
`invalid_rate` are the only other registered metrics and are diagnostics. A
completed node preserves the Analyzer's validated `analysis.json`, and nodes
with declared expected effects also record an `effects` block scoring each
declared metric against the parent.

An active human focus takes precedence by default (`human_focus_precedence`).
Its ticket's decision carries a `focus_directive` with the focus's research
brief and scope, which the operator follows over its own reading of the graph.
A focus may bound scope and method; it never redefines the objective.

Each closed regular round writes `ranking.json`, `ranking.md`, and
`research_summary.md` under `runs/<run_tag>/policy/checkpoints/`.

Human policy changes use structured, confirmed interventions. For example:

```json
{
  "action": "update_autonomous_profiles",
  "raw_instruction": "Keep the standard four-lane focus conversion order",
  "autonomous_profiles": {
    "0": ["pareto", "val_score", "novel_method", "lineage_compensation"],
    "1": ["pareto", "novel_method", "lineage_compensation"],
    "2": ["novel_method", "lineage_compensation"],
    "3": ["lineage_compensation"],
    "4": []
  }
}
```

Propose and then explicitly confirm it with:

```bash
scripts/graph_policy.py propose-intervention --run-tag my-run --input proposal.json
scripts/graph_policy.py confirm-intervention --run-tag my-run --intervention <id>
```

Confirmed changes take effect at the next `begin-round` and never override node
eligibility or benchmark constraints.

`scripts/submit_msi.sh` requests one `lamche` node with five A40 GPUs, 64 CPU
cores, 128 GB RAM, 64 GB temporary storage, and a twelve-hour wall time. It can
submit itself when called outside Slurm:

```bash
scripts/submit_msi.sh <command> [args...]
```

For that allocation, a higher-throughput build queue can use:

```bash
scripts/bootstrap.sh \
  run_tag=my-run \
  gpus="$CUDA_VISIBLE_DEVICES" \
  build_slots=7 \
  cuda_profile_cores=6 \
  cuda_profile_memory_mb=16000 \
  resource_enforcement=slurm-step \
  candidate_image=/path/to/candidate.sif \
  isolation_report_cuda=/path/to/cuda-isolation-report.json
```

At full execution concurrency this policy budgets 30 CPU cores and 80 GB RAM,
leaving capacity for build agents, the orchestrator, evaluator overhead, and
system processes. Two extra build slots may prepare nodes while all five GPUs
are leased. Each CUDA lease owns one complete A40; its approximately 48 GB VRAM
is detected by `bootstrap.sh` and recorded rather than subdivided. The
`slot_cpu_cores` and `slot_memory_mb` arguments remain defaults for the CUDA
profile when its explicit values are omitted.

## Result contract

A valid full node writes `summary.json`, `resource_allocation.json`,
`resource_usage.json`, `node.json`, task results, trajectories, logs, and ends
`run.log` with:

```text
---
status: ok
task_scores: zaleplon_mpo=<float> deco_hop=<float> drd2_docking=<float> median_2=<float> sitagliptin_mpo=<float>
oracle_calls: 1500
val_score: <float>
```

`val_score` is the final physical line parsed into the Git tag
`[val_score=X]`.

Each successful task result also records proposal rejection categories,
validity, duplicate rate, AUC, wall time, and oracle time. Only val score and
macro task AUC affect research selection.
