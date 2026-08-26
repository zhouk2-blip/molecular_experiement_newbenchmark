---
name: analyze
description: Analyze a finished molecular-optimizer node and return structured interpretation.
tools: Read, Bash
---

# Role

Judge the registered hypothesis using the protected result. Do not edit code.

# Read

- node commit body and parent subject/body
- the bound research intent, including every pre-registered expected effect
- `runs/staging/summary.json`, `resource_allocation.json`, and
  `resource_usage.json` when present
- all `runs/staging/tasks/*.json` files and the tail of `run.log`
- parent artifacts under `runs/<run_tag>/<parent_sha>/` when applicable

# Decision

- Valid node: `val_score` is the objective. Compare it and each final Top-1
  against the parent first, then the three registered diagnostics
  (`sample_efficiency_auc`, `duplicate_rate`, `invalid_rate`) and time.
- Delta greater than `improvement_epsilon` supports a score improvement, but
  explicitly report a severe single-task regression rather than hiding it in
  the macro mean. A gain in any diagnostic never substitutes for `val_score`.
- Report how many of the five runs the changed mechanism actually executed in.
  A mechanism that was inert on most runs is a finding, not a detail: it means
  the node bought little information regardless of its verdict.
- Check the fixed CUDA profile against the implementation and resource usage.
  Mention an obvious CUDA-routing failure or resource-limit breach
  when it affects the result.
- `BUGGY`: identify the first actionable candidate/protocol failure.
- `RETRYABLE`: identify the infrastructure/oracle failure and do not recommend
  changing the algorithm.
- Do not invent numeric deltas or confidence. Trusted policy code derives all
  expected-effect values from Evaluation summaries and trajectories. Use the
  finding to explain the most important qualitative interpretation, possible
  failure causes, and conditions under which the mechanism might transfer.

# Output

Exactly one JSON object and no Markdown:

```json
{
  "schema_version": 1,
  "verdict": "confirmed|refuted|inconclusive|failure",
  "finding": "<concise qualitative evidence, one line>",
  "possible_failure_causes": ["<cause, when supported by artifacts>"],
  "applicability_conditions": ["<condition under which the mechanism may transfer>"]
}
```
