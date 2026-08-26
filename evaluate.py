#!/usr/bin/env python3
"""Evaluate one optimizer on five independent POLI molecular tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import poli
from rdkit import Chem

from candidate_execution import (
    ApptainerAdapter,
    CandidateExecution,
    CandidateExecutionError,
    CandidatePolicyViolation,
    CandidateProgram,
    IsolationError,
    LocalSubprocessAdapter,
    ObjectiveSessionRequest,
    PrepareRequest,
    validate_candidate_program,
)
from prepared_artifact import (
    PreparedArtifact,
    PreparedArtifactError,
    PreparedArtifactPolicyViolation,
    PreparedArtifactSpec,
    PreparedArtifactStore,
)
from evaluation_contract import (
    BENCHMARK_OBJECTIVES,
    CandidateEvaluationResult,
    ObjectiveResult,
)


TASKS = BENCHMARK_OBJECTIVES


class CandidateError(RuntimeError):
    """The optimizer crashed, stalled, or violated the JSONL protocol."""


class OracleError(RuntimeError):
    """POLI or its objective failed independently of the optimizer."""


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    slugs = tuple(task["slug"] for task in config["tasks"])
    if slugs != TASKS:
        raise ValueError(f"benchmark tasks must be exactly {TASKS}")
    if int(config["initial_evaluations"]) != 10:
        raise ValueError("the benchmark requires exactly 10 initial molecules")
    if int(config["suggestion_batch_size"]) != 10:
        raise ValueError("the benchmark requires suggestion batches of exactly 10")
    return config


def canonicalize(smiles: str) -> str | None:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)


def create_oracle(task: str, seed: int, budget: int):
    """Use POLI's public unified factory; no task-specific wrapper is needed."""
    try:
        problem = poli.create(
            task,
            seed=seed,
            batch_size=None,
            parallelize=False,
            evaluation_budget=budget,
            string_representation="SMILES",
            quiet=True,
        )
    except Exception as exc:
        raise OracleError(f"could not create POLI task {task}: {exc}") from exc
    return problem.black_box


def score_smiles(oracle, task: str, smiles: Sequence[str], backend: str) -> list[float]:
    if backend == "fake":
        values = []
        for molecule in smiles:
            raw = hashlib.sha256(f"{task}\0{molecule}".encode()).digest()
            values.append(int.from_bytes(raw[:8], "big") / float(2**64 - 1))
        return values
    try:
        values = np.asarray(oracle(np.asarray(smiles, dtype=str)), dtype=float).reshape(-1)
    except Exception as exc:
        raise OracleError(f"POLI task {task} failed: {exc}") from exc
    if len(values) != len(smiles):
        raise OracleError(f"POLI returned {len(values)} scores for {len(smiles)} molecules")
    scores = [float(value) for value in values]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in scores):
        raise OracleError(f"POLI task {task} returned a score outside [0, 1]")
    return scores


def evaluate_task(
    task: str,
    seed: int,
    budget: int,
    initial_smiles: Sequence[str],
    execution: CandidateExecution,
    program: CandidateProgram,
    artifact_dir: Path,
    corpus: Path,
    output_dir: Path,
    device: str,
    backend: str,
    config: dict[str, Any],
) -> ObjectiveResult:
    started = time.monotonic()
    trajectory_path = output_dir / "trajectories" / f"{task}.jsonl"
    stderr_path = output_dir / "logs" / f"{task}.log"
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)

    canonical_initial = [canonicalize(smiles) for smiles in initial_smiles]
    if any(smiles is None for smiles in canonical_initial):
        raise ValueError("initial_smiles.json contains an invalid SMILES")
    canonical_initial = [str(smiles) for smiles in canonical_initial]
    if len(set(canonical_initial)) != len(canonical_initial):
        raise ValueError("initial_smiles.json contains duplicates")

    oracle = None if backend == "fake" else create_oracle(task, seed, budget)
    oracle_seconds = time.monotonic()
    initial_scores = score_smiles(oracle, task, canonical_initial, backend)
    oracle_seconds = time.monotonic() - oracle_seconds

    seen = dict(zip(canonical_initial, initial_scores))
    best = max(initial_scores)
    initial_best = best
    best_curve: list[float] = []
    with trajectory_path.open("w", encoding="utf-8") as trajectory:
        for smiles, score in zip(canonical_initial, initial_scores):
            best = max(best, score)
            best_curve.append(best)
            trajectory.write(
                json.dumps(
                    {
                        "evaluation": len(best_curve),
                        "source": "initial",
                        "smiles": smiles,
                        "score": score,
                        "best_so_far": best,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

        attempts = 0
        accepted_attempts = 0
        invalid_attempts = 0
        duplicate_attempts = 0
        budget_full_attempts = 0
        deadline = started + float(config["task_timeout_seconds"])
        request = ObjectiveSessionRequest(
            objective=task,
            program=program,
            corpus=corpus,
            artifact_dir=artifact_dir,
            stderr_path=stderr_path,
            device=device,
        )
        with execution.start_objective(request) as session:
            session.send(
                {
                    "type": "init",
                    "protocol_version": 1,
                    "seed": seed,
                    "initial_observations": [
                        {"smiles": smiles, "score": score}
                        for smiles, score in zip(canonical_initial, initial_scores)
                    ],
                    "budget_remaining": budget - len(seen),
                    "corpus_path": str(session.corpus_path),
                    "artifact_dir": str(session.artifact_dir),
                    "device": session.public_device,
                },
            )

            while len(seen) < budget:
                message = session.receive(deadline)
                if message.get("type") != "suggest":
                    raise CandidateError("expected a suggest message")
                suggestions = message.get("smiles")
                if not isinstance(suggestions, list):
                    raise CandidateError("suggest.smiles must be a list")
                expected_batch_size = int(config["suggestion_batch_size"])
                if len(suggestions) != expected_batch_size:
                    raise CandidateError(
                        f"suggest.smiles must contain exactly {expected_batch_size} entries"
                    )
                if not all(isinstance(item, str) for item in suggestions):
                    raise CandidateError("every suggestion must be a SMILES string")

                accepted_raw: list[str] = []
                accepted_canonical: list[str] = []
                rejected: list[dict[str, str]] = []
                batch_seen: set[str] = set()
                remaining = budget - len(seen)
                for raw in suggestions:
                    attempts += 1
                    if attempts > int(config["proposal_limit"]):
                        raise CandidateError("proposal limit exceeded")
                    canonical = canonicalize(raw)
                    if canonical is None:
                        invalid_attempts += 1
                        rejected.append({"smiles": raw, "reason": "invalid"})
                    elif canonical in seen or canonical in batch_seen:
                        duplicate_attempts += 1
                        rejected.append({"smiles": raw, "reason": "duplicate"})
                    elif len(accepted_canonical) >= remaining:
                        budget_full_attempts += 1
                        rejected.append({"smiles": raw, "reason": "budget_full"})
                    else:
                        accepted_attempts += 1
                        accepted_raw.append(raw)
                        accepted_canonical.append(canonical)
                        batch_seen.add(canonical)

                new_scores: list[float] = []
                if accepted_canonical:
                    before_oracle = time.monotonic()
                    new_scores = score_smiles(
                        oracle, task, accepted_canonical, backend
                    )
                    oracle_seconds += time.monotonic() - before_oracle

                accepted = []
                for raw, canonical, score in zip(
                    accepted_raw, accepted_canonical, new_scores
                ):
                    seen[canonical] = score
                    best = max(best, score)
                    best_curve.append(best)
                    accepted.append(
                        {"smiles": raw, "canonical_smiles": canonical, "score": score}
                    )
                    trajectory.write(
                        json.dumps(
                            {
                                "evaluation": len(seen),
                                "source": "optimizer",
                                "smiles": raw,
                                "canonical_smiles": canonical,
                                "score": score,
                                "best_so_far": best,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                trajectory.flush()
                session.send(
                    {
                        "type": "observe",
                        "accepted": accepted,
                        "rejected": rejected,
                        "evaluations_used": len(seen),
                        "budget_remaining": budget - len(seen),
                        "best_so_far": best,
                    },
                )

            session.send(
                {
                    "type": "stop",
                    "reason": "budget_exhausted",
                    "evaluations_used": budget,
                    "final_best": best,
                },
            )
            session.finish_after_stop(float(config["stop_grace_seconds"]))

    return ObjectiveResult.success(
        task=task,
        seed=seed,
        oracle_calls=len(seen),
        initial_top1=initial_best,
        final_top1=best,
        auc=sum(best_curve) / len(best_curve),
        accepted_attempts=accepted_attempts,
        invalid_attempts=invalid_attempts,
        duplicate_attempts=duplicate_attempts,
        budget_full_attempts=budget_full_attempts,
        oracle_seconds=oracle_seconds,
        wall_seconds=time.monotonic() - started,
        trajectory=trajectory_path.relative_to(output_dir).as_posix(),
    )


def safe_evaluate_task(**kwargs) -> ObjectiveResult:
    started = time.monotonic()
    task = kwargs["task"]
    seed = kwargs["seed"]
    status = ""
    error_kind = ""
    error = ""
    try:
        result = evaluate_task(**kwargs)
    except (CandidateError, CandidateExecutionError) as exc:
        status = "buggy"
        error_kind = "candidate"
        error = str(exc) or type(exc).__name__
    except IsolationError as exc:
        status = "retryable"
        error_kind = "isolation"
        error = str(exc) or type(exc).__name__
    except Exception as exc:
        status = "retryable"
        error_kind = "infrastructure"
        error = str(exc) or type(exc).__name__
    trajectory = kwargs["output_dir"] / "trajectories" / f"{task}.jsonl"
    if status:
        oracle_calls = (
            sum(1 for line in trajectory.read_text(encoding="utf-8").splitlines() if line)
            if trajectory.is_file()
            else 0
        )
        result = ObjectiveResult.failure(
            status=status,
            error_kind=error_kind,
            error=error,
            task=task,
            seed=seed,
            oracle_calls=oracle_calls,
            wall_seconds=time.monotonic() - started,
            trajectory=trajectory.relative_to(kwargs["output_dir"]).as_posix(),
        )
    write_json(
        kwargs["output_dir"] / "tasks" / f"{task}.json", result.to_dict()
    )
    return result


def run_tasks(common: dict[str, Any], device: str) -> list[ObjectiveResult]:
    """Run the hard-five serially on the node's explicitly selected device."""
    results = []
    for task in TASKS:
        result = safe_evaluate_task(**common, task=task, device=device)
        results.append(result)
        if result.status == "retryable":
            break
    return results


def write_preflight_failure(
    output_dir: Path,
    config: dict[str, Any],
    status: str,
    error_kind: str,
    error: str,
    seed: int,
    budget: int,
    started: float,
) -> int:
    summary = CandidateEvaluationResult.preflight_failure(
        suite=config["suite"],
        status=status,
        error_kind=error_kind,
        error=error,
        seed=seed,
        budget_per_task=budget,
        initial_evaluations=int(config["initial_evaluations"]),
        wall_seconds=time.monotonic() - started,
    )
    write_json(output_dir / "summary.json", summary.to_dict())
    print("---")
    print(f"status: {status}")
    print("task_scores: " + " ".join(f"{task}=nan" for task in TASKS))
    print("oracle_calls: 0")
    print("val_score: nan")
    return 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-python", type=Path)
    parser.add_argument(
        "--candidate-execution",
        choices=("local", "apptainer"),
        default="local",
    )
    parser.add_argument("--candidate-image", type=Path)
    parser.add_argument("--isolation-report", type=Path)
    parser.add_argument(
        "--session-root", type=Path, default=Path(".candidate-sessions")
    )
    parser.add_argument("--config", type=Path, default=Path("benchmark_tasks.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--artifact-cache", type=Path, default=Path(".candidate-cache"))
    parser.add_argument("--requirements-lock", type=Path)
    parser.add_argument("--package-manifest", type=Path, action="append", default=[])
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--oracle-backend", choices=("poli", "fake"), default="poli")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--allow-nonstandard-budget", action="store_true")
    args = parser.parse_args()

    started = time.monotonic()
    config = load_config(args.config)
    standard_budget = int(config["evaluation_budget"])
    budget = args.budget or standard_budget
    if budget != standard_budget and not args.allow_nonstandard_budget:
        parser.error("nonstandard budget requires --allow-nonstandard-budget")
    if budget <= int(config["initial_evaluations"]):
        parser.error("budget must be greater than the 10 initial evaluations")

    candidate = args.candidate.resolve()
    candidate_python = (
        args.candidate_python.absolute()
        if args.candidate_python
        else Path(sys.executable).resolve()
    )
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = data_dir / "guacamol_v1_train.smiles"
    manifest = data_dir / "manifest.json"
    initial_payload = json.loads((data_dir / "initial_smiles.json").read_text())
    initial_smiles = initial_payload["smiles"]

    if args.candidate_execution == "local":
        execution: CandidateExecution = LocalSubprocessAdapter(
            args.session_root.resolve()
        )
    else:
        if args.candidate_image is None or args.isolation_report is None:
            parser.error(
                "apptainer execution requires --candidate-image and --isolation-report"
            )
        try:
            execution = ApptainerAdapter(
                image=args.candidate_image,
                isolation_report=args.isolation_report,
                scratch_root=args.session_root,
            )
        except IsolationError as exc:
            return write_preflight_failure(
                output_dir,
                config,
                "retryable",
                "isolation",
                str(exc),
                args.seed,
                budget,
                started,
            )
    if args.oracle_backend == "poli" and not execution.formal:
        parser.error("POLI evaluation requires a formal Candidate Execution adapter")
    program = CandidateProgram(
        entrypoint=candidate,
        python_executable=candidate_python,
    )
    dependency_lock = (
        args.requirements_lock.resolve() if args.requirements_lock else None
    )
    package_manifests = [path.resolve() for path in args.package_manifest]
    try:
        candidate_identity = validate_candidate_program(
            program, dependency_lock, package_manifests
        )
    except CandidatePolicyViolation as exc:
        write_json(output_dir / "candidate_execution.json", execution.audit_record())
        return write_preflight_failure(
            output_dir,
            config,
            "buggy",
            "candidate_policy",
            str(exc),
            args.seed,
            budget,
            started,
        )
    execution_audit = execution.audit_record()
    execution_audit["candidate_identity"] = candidate_identity
    execution_audit["device"] = args.device
    write_json(output_dir / "candidate_execution.json", execution_audit)

    prepare_timeout = float(config["prepare_timeout_seconds"])
    artifact_store = PreparedArtifactStore(
        args.artifact_cache.resolve(),
        lock_timeout_seconds=prepare_timeout + 60.0,
    )
    artifact_spec = PreparedArtifactSpec(
        candidate_source=program.entrypoint,
        data_manifest=manifest,
        dependency_lock=dependency_lock,
        package_manifests=package_manifests,
        device=args.device,
        runtime_identity={
            "candidate_python_abi": candidate_identity["python_abi"],
            "candidate_execution": {
                key: execution_audit.get(key)
                for key in (
                    "adapter",
                    "formal",
                    "adapter_version",
                    "image_sha256",
                    "profile",
                )
                if key in execution_audit
            },
        },
        seed=args.seed,
    )

    def produce_prepared_artifact(staging: Path) -> None:
        execution.prepare(
            PrepareRequest(
                program=program,
                corpus=corpus,
                artifact_dir=staging,
                stderr_path=output_dir / "candidate_prepare.log",
                device=args.device,
                timeout_seconds=prepare_timeout,
                seed=args.seed,
            )
        )

    try:
        prepared_artifact: PreparedArtifact = artifact_store.materialize(
            artifact_spec, produce_prepared_artifact
        )
    except CandidateExecutionError as exc:
        return write_preflight_failure(
            output_dir,
            config,
            "buggy",
            "candidate",
            str(exc),
            args.seed,
            budget,
            started,
        )
    except PreparedArtifactPolicyViolation as exc:
        return write_preflight_failure(
            output_dir,
            config,
            "buggy",
            "candidate_artifact_policy",
            str(exc),
            args.seed,
            budget,
            started,
        )
    except IsolationError as exc:
        return write_preflight_failure(
            output_dir,
            config,
            "retryable",
            "isolation",
            str(exc),
            args.seed,
            budget,
            started,
        )
    except PreparedArtifactError as exc:
        return write_preflight_failure(
            output_dir,
            config,
            "retryable",
            "prepared_artifact_publication",
            str(exc),
            args.seed,
            budget,
            started,
        )
    artifact_dir = prepared_artifact.path
    execution_audit = execution.audit_record()
    execution_audit["candidate_identity"] = candidate_identity
    execution_audit["device"] = args.device
    execution_audit["prepared_artifact"] = prepared_artifact.audit_record()
    write_json(output_dir / "candidate_execution.json", execution_audit)
    common = {
        "seed": args.seed,
        "budget": budget,
        "initial_smiles": initial_smiles,
        "execution": execution,
        "program": program,
        "artifact_dir": artifact_dir,
        "corpus": corpus,
        "output_dir": output_dir,
        "backend": args.oracle_backend,
        "config": config,
    }
    results = run_tasks(common, args.device)
    evaluation_result = CandidateEvaluationResult.from_objectives(
        suite=config["suite"],
        standard=(
            args.oracle_backend == "poli"
            and budget == standard_budget
            and args.seed == int(config["seed"])
            and execution.formal
        ),
        seed=args.seed,
        budget_per_task=budget,
        initial_evaluations=int(config["initial_evaluations"]),
        objectives=results,
        wall_seconds=time.monotonic() - started,
    )
    summary = evaluation_result.to_dict()
    status = evaluation_result.status
    val_score = evaluation_result.val_score
    complete = status == "ok"
    write_json(output_dir / "summary.json", summary)
    execution_audit = execution.audit_record()
    execution_audit["candidate_identity"] = candidate_identity
    execution_audit["device"] = args.device
    execution_audit["prepared_artifact"] = prepared_artifact.audit_record()
    write_json(output_dir / "candidate_execution.json", execution_audit)
    write_json(
        output_dir / "resource_usage.json",
        {
            "platform": platform.platform(),
            "hostname": platform.node(),
            "device": args.device,
            "cpu_cores": int(os.environ.get("HACO_CPU_CORES", "1")),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "task_workers": 1,
            "wall_seconds": summary["wall_seconds"],
        },
    )
    scores_by_task = {
        result.task: (
            f'{float(result.to_dict()["final_top1"]):.12g}'
            if result.status == "ok"
            else "nan"
        )
        for result in results
    }
    print("---")
    print(f"status: {status}")
    print(
        "task_scores: "
        + " ".join(f"{task}={scores_by_task[task]}" for task in TASKS)
    )
    print(f"oracle_calls: {evaluation_result.total_oracle_evaluations}")
    print(f"val_score: {val_score if val_score is not None else 'nan'}")
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
