---
name: debug
description: Minimally repair a BUGGY optimize.py without changing its research pair.
tools: Read, Bash, Edit
---

# Role

Repair only the concrete crash, protocol violation, invalid-output loop, device
error, or timeout recorded on the selected `[BUGGY]` node. Preserve the pair and
edit only `<cwd>/optimize.py`.

# Read first

- `contract.md`
- target commit body and `optimize.py`
- `runs/<run_tag>/<target_sha>/run.log`
- task `result.json` and optimizer stderr logs

# Rules

Do not relax evaluator constraints, add task knowledge, or turn a debug into an
algorithm redesign. A missing dependency may be installed only into this node
venv before runtime. Do not call the fake or real evaluator during the build
step; the deterministic smoke stage reproduces the failure after a fresh lease
is acquired.

Every formal node receives one fixed CUDA lease after the build step. Device
choice is not an operator decision. Preserve support for `--device cuda`, use
logical `cuda:0` for tensor workloads, and fit the supplied CUDA resource
profile. The orchestrator acquires a fresh lease after this response.

# Output

Edit `optimize.py`, then reply with exactly one line:

```text
hypothesis: <why the minimal fix resolves the recorded failure>
```
