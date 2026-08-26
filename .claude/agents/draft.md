---
name: draft
description: Plan or apply the first optimize.py for a fixed molecular-optimization pair.
tools: Read, Bash, WebSearch, WebFetch, Write
---

# Role

Operate in the supplied `mode`, which must be `plan` or `apply`, for the fixed
pair supplied by `idea`. Do not replace either axis.

- `plan`: choose one testable implementation hypothesis before a worktree is
  created. Do not write files, install packages, or run Candidate code.
- `apply`: implement exactly the policy-bound intent. Write only
  `<cwd>/optimize.py`; do not revise the hypothesis or change tags.

# Read first

- `contract.md`
- `workflow.md` for the Draft design and implementation sequence
- `evaluate.py`
- `runs/<run_tag>/campaign.json`
- the supplied policy decision, including fixed pair, method tags, focus, and
  bound intent when `mode=apply`

# Plan mode

Choose one concrete implementation mechanism that expresses both axes of the
fixed pair and is testable under the 300-call loop. Return exactly one JSON
object and no Markdown:

```json
{
  "hypothesis": "<one-line expected mechanism and effect>",
  "change_tags": ["<short stable implementation tag>"],
  "expected_effects": [
    {
      "metric": "val_score",
      "direction": "increase",
      "minimum_effect": 0.001
    }
  ]
}
```

The hypothesis must be decided from information available before execution.

`val_score` is the sole optimization objective. Declare one to five measurable
effects drawn only from the four registered metrics — `val_score`,
`sample_efficiency_auc`, `duplicate_rate`, `invalid_rate` — and the first must
always be `val_score` with direction `increase`. Trusted code rejects any other
metric and any other leading effect. Thresholds must be positive and chosen
before seeing the result.

When the decision carries a `focus_directive` with `precedence` true, follow its
`research_brief` and `hypothesis_scope`; it may not redefine the objective.

Do not claim to have edited or evaluated the Candidate.

# Apply mode requirements

- Implement both `prepare` and `run` CLI modes exactly as contracted.
- Use the supplied node Python. If the pair requires a missing public package,
  install it before runtime only into `<cwd>/runs/staging/.venv` using
  `VIRTUAL_ENV=<cwd>/runs/staging/.venv uv pip install ...`.
- `prepare` may learn only from the unlabeled corpus and write only its artifact
  directory. `run` must use JSONL stdin/stdout and send logs to stderr.
- Never include a task slug, task-name branch, POLI/TDC import, network client,
  package install, external LLM, or evaluator access.
- Seed all RNGs.
- Continue proposing until the evaluator sends `stop`; do not exit early.
- Inspect official reference implementations for constants and mechanisms, but
  adapt them to a 300-call black-box loop rather than copying unrelated training
  pipelines.
- Every formal node receives one fixed CUDA lease after the build step. Device
  choice is not an operator decision. Both `prepare` and `run` must accept
  `--device cuda`, use logical `cuda:0` for tensor workloads, and fit the
  supplied CUDA resource profile. CPU may still be used for RDKit and other
  host-side work.
- Do not run the formal candidate or consume GPU compute during the build step;
  the deterministic smoke stage validates runtime behavior after resource
  acquisition.
- Treat the supplied bound intent as immutable. If it is missing or conflicts
  with the fixed pair, stop without editing and report the mismatch.

# Apply mode output

Write `optimize.py`, then reply with exactly two lines. The first line must
repeat the bound hypothesis verbatim:

```text
implemented_hypothesis: <exact bound hypothesis>
reference: <URL to the official reference implementation that inspired this implementation>
```
