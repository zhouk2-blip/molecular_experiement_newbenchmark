"""Execute untrusted Candidate programs behind one narrow process seam.

The evaluator owns message meaning, oracle access, and scoring.  This module owns
process creation, JSONL transport, timeouts, process-tree cleanup, and fresh
Objective Session scratch directories.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence


ISOLATION_CONTRACT_VERSION = 2
ISOLATION_REPORT_SCHEMA_VERSION = 2
UNBOUNDED_PROCESS_LIMIT = "none"


def host_cgroup_mode() -> str:
    """Return the launch-relevant host cgroup mode.

    Apptainer's non-root resource flags require a single unified cgroup v2
    hierarchy. Hybrid hierarchies are treated as cgroup v1 because they cannot
    safely use that launch path.
    """
    try:
        lines = [
            line
            for line in Path("/proc/self/cgroup").read_text(
                encoding="utf-8"
            ).splitlines()
            if line
        ]
    except OSError:
        lines = []
    if (
        len(lines) == 1
        and lines[0].split(":", 2)[:2] == ["0", ""]
        and Path("/sys/fs/cgroup/cgroup.controllers").is_file()
    ):
        return "v2-unified"
    return "v1"


def current_cgroup_limit(
    v2_filename: str,
    v1_controller: str,
    v1_filename: str,
    *,
    proc_cgroup_path: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> int | None:
    """Return the tightest limit inherited from the current cgroup ancestors."""
    try:
        lines = proc_cgroup_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []

    candidates: list[Path] = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, relative = parts
        if hierarchy == "0" and not controllers:
            controller_root = cgroup_root
            filename = v2_filename
        elif v1_controller in controllers.split(","):
            controller_root = cgroup_root / v1_controller
            filename = v1_filename
        else:
            continue
        current = controller_root / relative.lstrip("/")
        while current == controller_root or controller_root in current.parents:
            candidates.append(current / filename)
            if current == controller_root:
                break
            current = current.parent

    candidates.extend(
        (
            cgroup_root / v2_filename,
            cgroup_root / v1_controller / v1_filename,
        )
    )
    limits: list[int] = []
    for path in candidates:
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if value == "max":
            continue
        try:
            limits.append(int(value))
        except ValueError:
            continue
    return min(limits) if limits else None


def _validated_process_limit(
    process_limit: Mapping[str, Any],
) -> tuple[str, str, None]:
    mechanism = process_limit.get("mechanism")
    scope = process_limit.get("scope")
    bounded = process_limit.get("bounded")
    limit = process_limit.get("limit")
    if mechanism != UNBOUNDED_PROCESS_LIMIT:
        raise IsolationError("Isolation Report has an unsupported process limit")
    if scope != "slurm-step":
        raise IsolationError("Isolation Report has the wrong process-limit scope")
    if bounded is not False or limit is not None:
        raise IsolationError("Isolation Report must explicitly disable process bounds")
    return mechanism, scope, limit


def apptainer_launch_prefix(
    *,
    executable: Path,
    scratch: Path,
    process_limit: Mapping[str, Any],
    device: str,
    cuda_visible_devices: str,
) -> list[str]:
    """Build the launch prefix shared by the formal adapter and its probe."""
    _validated_process_limit(process_limit)
    scratch_text = str(scratch.resolve())
    if ":" in scratch_text:
        raise IsolationError("Candidate scratch path cannot contain a colon")

    command = [
        str(executable),
        "exec",
        "--containall",
        "--cleanenv",
        "--no-mount",
        "cwd,hostfs,bind-paths",
        "--net",
        "--network",
        "none",
    ]
    command.extend(
        (
            "--home",
            f"{scratch_text}:/candidate-scratch",
            "--pwd",
            "/candidate-scratch",
        )
    )
    if device == "cuda":
        mappings = [item.strip() for item in cuda_visible_devices.split(",") if item]
        if len(mappings) != 1:
            raise IsolationError("CUDA launch requires exactly one Slurm device mapping")
        command.extend(("--env", f"CUDA_VISIBLE_DEVICES={mappings[0]}", "--nv"))
    elif device == "cpu":
        command.extend(("--env", "CUDA_VISIBLE_DEVICES="))
    else:
        raise IsolationError("formal launch device must be cpu or cuda")
    return command


class CandidateExecutionError(RuntimeError):
    """The Candidate process failed or violated the transport contract."""


class CandidatePolicyViolation(CandidateExecutionError):
    """The Candidate contains a dependency or source forbidden by policy."""


class IsolationError(RuntimeError):
    """The requested execution adapter could not enforce its isolation profile."""


@dataclass(frozen=True)
class CandidateProgram:
    """Immutable entrypoint and interpreter for one Candidate."""

    entrypoint: Path
    python_executable: Path


@dataclass(frozen=True)
class PrepareRequest:
    """Inputs visible while a Candidate creates its Prepared Artifact."""

    program: CandidateProgram
    corpus: Path
    artifact_dir: Path
    stderr_path: Path
    device: str
    timeout_seconds: float
    seed: int = 0


@dataclass(frozen=True)
class ObjectiveSessionRequest:
    """Inputs visible during one isolated Objective Session."""

    objective: str
    program: CandidateProgram
    corpus: Path
    artifact_dir: Path
    stderr_path: Path
    device: str


class CandidateExecution(Protocol):
    """Public seam used by the Evaluator for Candidate process execution."""

    formal: bool
    name: str

    def prepare(self, request: PrepareRequest) -> None: ...

    def start_objective(
        self, request: ObjectiveSessionRequest
    ) -> CandidateSession: ...

    def audit_record(self) -> dict[str, Any]: ...


class CandidateSession:
    """Bidirectional JSONL channel to one Candidate Objective Session."""

    def __init__(
        self,
        process: subprocess.Popen[str],
        stderr_file,
        scratch_dir: Path,
        corpus_path: Path,
        artifact_dir: Path,
        public_device: str,
        objective: str,
        summary_sink: Callable[[dict[str, Any]], None],
    ) -> None:
        self._process = process
        self._stderr_file = stderr_file
        self._scratch_dir = scratch_dir
        self.corpus_path = corpus_path
        self.artifact_dir = artifact_dir
        self.public_device = public_device
        self._objective = objective
        self._summary_sink = summary_sink
        self._closed = False
        self._selector = selectors.DefaultSelector()
        if process.stdout is None:
            self.close()
            raise IsolationError("candidate stdout pipe was not created")
        self._selector.register(process.stdout, selectors.EVENT_READ)

    def __enter__(self) -> CandidateSession:
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()

    def send(self, payload: dict[str, Any]) -> None:
        if self._process.stdin is None:
            raise CandidateExecutionError("candidate stdin is closed")
        try:
            self._process.stdin.write(
                json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
            )
            self._process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise CandidateExecutionError("candidate closed its input") from exc

    def receive(self, deadline: float) -> dict[str, Any]:
        if self._process.stdout is None:
            raise CandidateExecutionError("candidate stdout is closed")
        import time

        remaining = deadline - time.monotonic()
        if remaining <= 0 or not self._selector.select(remaining):
            raise CandidateExecutionError("candidate Objective Session timed out")
        line = self._process.stdout.readline()
        if not line:
            raise CandidateExecutionError(
                f"candidate exited early with code {self._process.poll()}"
            )
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CandidateExecutionError(
                "candidate stdout must contain only JSONL messages"
            ) from exc
        if not isinstance(message, dict):
            raise CandidateExecutionError("candidate message must be a JSON object")
        return message

    def finish_after_stop(self, grace_seconds: float) -> None:
        """Require a clean, silent exit after the evaluator sends stop."""
        try:
            return_code = self._process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired as exc:
            raise CandidateExecutionError("candidate did not exit after stop") from exc
        if return_code != 0:
            raise CandidateExecutionError(
                f"candidate exited with code {return_code} after stop"
            )
        assert self._process.stdout is not None
        if self._process.stdout.read():
            raise CandidateExecutionError("candidate wrote extra stdout after stop")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._selector.close()
        _terminate_process_group(self._process)
        for stream in (self._process.stdin, self._process.stdout):
            if stream is not None:
                stream.close()
        self._stderr_file.close()
        self._summary_sink(_scratch_summary(self._scratch_dir, self._objective))
        shutil.rmtree(self._scratch_dir, ignore_errors=True)


class LocalSubprocessAdapter:
    """Non-formal adapter for fake-oracle development and conformance tests."""

    formal = False
    name = "local-subprocess"

    def __init__(self, scratch_root: Path) -> None:
        self._scratch_root = scratch_root.resolve()
        self._scratch_root.mkdir(parents=True, exist_ok=True)
        self._objective_sessions: list[dict[str, Any]] = []

    def prepare(self, request: PrepareRequest) -> None:
        scratch_dir = self._new_scratch("prepare")
        request.artifact_dir.mkdir(parents=True, exist_ok=True)
        request.stderr_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            str(request.program.python_executable),
            str(request.program.entrypoint),
            "prepare",
            "--corpus",
            str(request.corpus),
            "--artifact-dir",
            str(request.artifact_dir),
            "--seed",
            str(request.seed),
            "--device",
            _public_device(request.device),
        ]
        try:
            with request.stderr_path.open("w", encoding="utf-8") as log:
                try:
                    process = subprocess.Popen(
                        command,
                        cwd=scratch_dir,
                        env=_candidate_environment(request.device, scratch_dir),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                except OSError as exc:
                    raise CandidateExecutionError(
                        f"could not launch candidate prepare: {exc}"
                    ) from exc
                try:
                    return_code = process.wait(timeout=request.timeout_seconds)
                except subprocess.TimeoutExpired as exc:
                    raise CandidateExecutionError("candidate prepare timed out") from exc
                finally:
                    _terminate_process_group(process)
            if return_code != 0:
                raise CandidateExecutionError(
                    "candidate prepare failed; see candidate_prepare.log"
                )
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def start_objective(self, request: ObjectiveSessionRequest) -> CandidateSession:
        scratch_dir = self._new_scratch(request.objective)
        request.stderr_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_file = request.stderr_path.open("w", encoding="utf-8")
        command = [
            str(request.program.python_executable),
            str(request.program.entrypoint),
            "run",
            "--artifact-dir",
            str(request.artifact_dir),
            "--device",
            _public_device(request.device),
        ]
        try:
            process = subprocess.Popen(
                command,
                cwd=scratch_dir,
                env=_candidate_environment(request.device, scratch_dir),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except Exception:
            stderr_file.close()
            shutil.rmtree(scratch_dir, ignore_errors=True)
            raise
        return CandidateSession(
            process,
            stderr_file,
            scratch_dir,
            request.corpus,
            request.artifact_dir,
            _public_device(request.device),
            request.objective,
            self._objective_sessions.append,
        )

    def audit_record(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "formal": self.formal,
            "session_scratch_policy": "fresh-and-delete",
            "network_isolation": False,
            "filesystem_isolation": False,
            "objective_sessions": list(self._objective_sessions),
        }

    def _new_scratch(self, label: str) -> Path:
        safe_label = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in label
        )
        return Path(
            tempfile.mkdtemp(prefix=f"{safe_label}-", dir=self._scratch_root)
        ).resolve()


class ApptainerAdapter:
    """Fail-closed formal adapter backed by a verified Apptainer profile."""

    formal = True
    name = "apptainer"
    _required_probes = {
        "filesystem_allowlist",
        "network_none",
        "fresh_objective_session",
        "pid_namespace",
        "process_tree_cleanup",
        "mounts_read_only",
        "host_secrets_absent",
        "resource_limits",
        "device_isolation",
        "oracle_packages_absent",
        "nested_runtime_absent",
    }

    def __init__(
        self,
        image: Path,
        isolation_report: Path,
        scratch_root: Path,
    ) -> None:
        self._image = image.resolve()
        self._report_path = isolation_report.resolve()
        self._scratch_root = scratch_root.resolve()
        self._scratch_root.mkdir(parents=True, exist_ok=True)
        report = self._load_report()
        if report.get("status") != "passed":
            raise IsolationError("Isolation Report did not pass")
        if report.get("schema_version") != ISOLATION_REPORT_SCHEMA_VERSION:
            raise IsolationError("unsupported Isolation Report schema")
        if report.get("isolation_contract_version") != ISOLATION_CONTRACT_VERSION:
            raise IsolationError("Isolation Report covers a different launch contract")
        if report.get("adapter") != self.name:
            raise IsolationError("Isolation Report is for a different adapter")
        if not self._image.is_file():
            raise IsolationError("Apptainer image is missing")
        image_sha256 = _sha256_file(self._image)
        if report.get("image_sha256") != image_sha256:
            raise IsolationError("Apptainer image does not match Isolation Report")
        probes = report.get("probes")
        if not isinstance(probes, dict):
            raise IsolationError("Isolation Report probes are missing")
        failed = sorted(
            probe for probe in self._required_probes if probes.get(probe) is not True
        )
        if failed:
            raise IsolationError(
                "Isolation Report is missing passed probes: " + ", ".join(failed)
            )
        profile = report.get("profile")
        if not isinstance(profile, dict) or profile.get("device") not in {
            "cpu",
            "cuda",
        }:
            raise IsolationError("Isolation Report has no valid resource profile")
        if not isinstance(profile.get("cpu_cores"), int) or profile["cpu_cores"] < 1:
            raise IsolationError("Isolation Report has no positive CPU limit")
        if not isinstance(profile.get("memory_mb"), int) or profile["memory_mb"] < 1:
            raise IsolationError("Isolation Report has no positive memory limit")
        expected_gpu_count = 1 if profile["device"] == "cuda" else 0
        if profile.get("gpu_count") != expected_gpu_count:
            raise IsolationError("Isolation Report has the wrong GPU count")
        if profile.get("resource_enforcement") != "slurm-step":
            raise IsolationError("Isolation Report was not produced under slurm-step")
        process_limit = profile.get("process_limit")
        if not isinstance(process_limit, dict):
            raise IsolationError("Isolation Report has no process-limit contract")
        _validated_process_limit(process_limit)
        cgroup_mode = profile.get("cgroup_mode")
        if cgroup_mode not in {"v1", "v2-unified"}:
            raise IsolationError("Isolation Report has no valid cgroup mode")
        if not isinstance(profile.get("python_abi"), str):
            raise IsolationError("Isolation Report has no Python ABI")
        container_python = profile.get("container_python")
        if (
            not isinstance(container_python, str)
            or not container_python.startswith("/")
        ):
            raise IsolationError("Isolation Report has no absolute container Python")
        executable_value = report.get("executable")
        if not isinstance(executable_value, str) or not executable_value:
            raise IsolationError("Isolation Report has no Apptainer executable")
        executable = (
            executable_value
            if Path(executable_value).is_absolute()
            else shutil.which(executable_value)
        )
        if not executable or not Path(executable).is_file():
            raise IsolationError("verified Apptainer executable is unavailable")
        self._executable = Path(executable).resolve()
        self._profile = profile
        self._report = report
        self._image_sha256 = image_sha256
        self._report_sha256 = _sha256_file(self._report_path)
        self._image_stat = _stable_file_stat(self._image)
        self._report_stat = _stable_file_stat(self._report_path)
        self._objective_sessions: list[dict[str, Any]] = []
        self._lightweight_checks: list[dict[str, Any]] = []

    def prepare(self, request: PrepareRequest) -> None:
        self._require_profile(request.device)
        request.artifact_dir.mkdir(parents=True, exist_ok=True)
        request.stderr_path.parent.mkdir(parents=True, exist_ok=True)
        scratch_dir = self._new_scratch("prepare")
        self._lightweight_preflight("prepare", request.device, scratch_dir)
        command = self._command(
            request.program,
            request.corpus,
            request.artifact_dir,
            scratch_dir,
            request.device,
            artifact_writable=True,
            candidate_arguments=[
                "prepare",
                "--corpus",
                "/candidate-input/corpus.smiles",
                "--artifact-dir",
                "/candidate-output/artifact",
                "--seed",
                str(request.seed),
                "--device",
                _public_device(request.device),
            ],
        )
        try:
            with request.stderr_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    cwd=scratch_dir,
                    env=_apptainer_host_environment(),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                try:
                    return_code = process.wait(timeout=request.timeout_seconds)
                except subprocess.TimeoutExpired as exc:
                    raise CandidateExecutionError("candidate prepare timed out") from exc
                finally:
                    _terminate_process_group(process)
            if return_code != 0:
                raise CandidateExecutionError(
                    "candidate prepare failed; see candidate_prepare.log"
                )
        except OSError as exc:
            raise IsolationError(f"could not launch Apptainer: {exc}") from exc
        finally:
            shutil.rmtree(scratch_dir, ignore_errors=True)

    def start_objective(self, request: ObjectiveSessionRequest) -> CandidateSession:
        self._require_profile(request.device)
        request.stderr_path.parent.mkdir(parents=True, exist_ok=True)
        scratch_dir = self._new_scratch(request.objective)
        self._lightweight_preflight(request.objective, request.device, scratch_dir)
        command = self._command(
            request.program,
            request.corpus,
            request.artifact_dir,
            scratch_dir,
            request.device,
            artifact_writable=False,
            candidate_arguments=[
                "run",
                "--artifact-dir",
                "/candidate-input/artifact",
                "--device",
                _public_device(request.device),
            ],
        )
        stderr_file = request.stderr_path.open("w", encoding="utf-8")
        try:
            process = subprocess.Popen(
                command,
                cwd=scratch_dir,
                env=_apptainer_host_environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            stderr_file.close()
            shutil.rmtree(scratch_dir, ignore_errors=True)
            raise IsolationError(f"could not launch Apptainer: {exc}") from exc
        return CandidateSession(
            process,
            stderr_file,
            scratch_dir,
            Path("/candidate-input/corpus.smiles"),
            Path("/candidate-input/artifact"),
            _public_device(request.device),
            request.objective,
            self._objective_sessions.append,
        )

    def audit_record(self) -> dict[str, Any]:
        return {
            "adapter": self.name,
            "formal": self.formal,
            "adapter_version": self._report.get("version"),
            "image_sha256": self._image_sha256,
            "isolation_report_sha256": self._report_sha256,
            "profile": self._profile,
            "mount_policy": "phase-specific-allowlist",
            "network_policy": "none",
            "session_scratch_policy": "fresh-and-delete",
            "objective_sessions": list(self._objective_sessions),
            "lightweight_checks": list(self._lightweight_checks),
        }

    def _load_report(self) -> dict[str, Any]:
        try:
            payload = json.loads(self._report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IsolationError(f"could not read Isolation Report: {exc}") from exc
        if not isinstance(payload, dict):
            raise IsolationError("Isolation Report must be a JSON object")
        return payload

    def _require_profile(self, device: str) -> None:
        if device != self._profile["device"]:
            raise IsolationError(
                f"Isolation Report covers {self._profile['device']}, not {device}"
            )

    def _new_scratch(self, label: str) -> Path:
        safe_label = "".join(
            character if character.isalnum() or character in "-_" else "-"
            for character in label
        )
        return Path(
            tempfile.mkdtemp(prefix=f"{safe_label}-", dir=self._scratch_root)
        ).resolve()

    def _lightweight_preflight(
        self, phase: str, device: str, scratch_dir: Path
    ) -> None:
        self._require_profile(device)
        if _stable_file_stat(self._image) != self._image_stat:
            raise IsolationError("Apptainer image changed after report validation")
        if _stable_file_stat(self._report_path) != self._report_stat:
            raise IsolationError("Isolation Report changed after validation")
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
            raise IsolationError("formal Candidate execution must run inside an srun step")
        if any(scratch_dir.iterdir()):
            raise IsolationError("Objective Session scratch is not fresh")
        affinity_count = (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        )
        if affinity_count is None or affinity_count > int(self._profile["cpu_cores"]):
            raise IsolationError("Slurm CPU affinity exceeds the verified profile")
        memory_limit = _cgroup_memory_limit()
        memory_ceiling = int(int(self._profile["memory_mb"]) * 1024 * 1024 * 1.05)
        if memory_limit is None or memory_limit > memory_ceiling:
            raise IsolationError("Slurm memory limit exceeds the verified profile")
        actual_cgroup_mode = host_cgroup_mode()
        if actual_cgroup_mode != self._profile["cgroup_mode"]:
            raise IsolationError("host cgroup mode differs from the verified profile")
        process_limit = self._profile["process_limit"]
        mechanism, _scope, _limit = _validated_process_limit(process_limit)
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if device == "cuda" and not visible_devices:
            raise IsolationError("CUDA profile has no Slurm device mapping")
        self._lightweight_checks.append(
            {
                "phase": phase,
                "status": "passed",
                "cpu_affinity_count": affinity_count,
                "memory_limit_bytes": memory_limit,
                "host_device_mapping": visible_devices,
                "cgroup_mode": actual_cgroup_mode,
                "process_limit_mechanism": mechanism,
                "bounded_processes": False,
            }
        )

    def _command(
        self,
        program: CandidateProgram,
        corpus: Path,
        artifact_dir: Path,
        scratch_dir: Path,
        device: str,
        artifact_writable: bool,
        candidate_arguments: list[str],
    ) -> list[str]:
        entrypoint = program.entrypoint.resolve()
        environment_root = program.python_executable.parent.parent.resolve()
        site_packages, python_abi = _candidate_site_packages(environment_root)
        if python_abi != self._profile["python_abi"]:
            raise IsolationError(
                f"Candidate environment ABI is {python_abi}, but report covers "
                f"{self._profile['python_abi']}"
            )
        for path, label in (
            (entrypoint, "candidate entrypoint"),
            (program.python_executable.resolve(), "candidate interpreter"),
            (corpus.resolve(), "public corpus"),
            (artifact_dir.resolve(), "Prepared Artifact"),
        ):
            if not path.exists():
                raise IsolationError(f"{label} is missing")
            if ":" in str(path):
                raise IsolationError(f"{label} path cannot contain a colon")
        container_artifact = (
            "/candidate-output/artifact"
            if artifact_writable
            else "/candidate-input/artifact"
        )
        artifact_mode = "rw" if artifact_writable else "ro"
        binds = [
            _bind_spec(entrypoint, "/candidate/optimize.py", "ro"),
            _bind_spec(environment_root, "/candidate-env", "ro"),
            _bind_spec(corpus.resolve(), "/candidate-input/corpus.smiles", "ro"),
            _bind_spec(artifact_dir.resolve(), container_artifact, artifact_mode),
        ]
        command = apptainer_launch_prefix(
            executable=self._executable,
            scratch=scratch_dir,
            process_limit=self._profile["process_limit"],
            device=device,
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        )
        for bind in binds:
            command.extend(("--bind", bind))
        for setting in (
            "TMPDIR=/candidate-scratch",
            "XDG_CACHE_HOME=/candidate-scratch/.cache",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
            "PYTHONUNBUFFERED=1",
            f"PYTHONPATH=/candidate-env/{site_packages.relative_to(environment_root)}",
            f"OMP_NUM_THREADS={self._profile['cpu_cores']}",
            f"MKL_NUM_THREADS={self._profile['cpu_cores']}",
            f"OPENBLAS_NUM_THREADS={self._profile['cpu_cores']}",
        ):
            command.extend(("--env", setting))
        command.extend(
            (
                str(self._image),
                self._profile["container_python"],
                "/candidate/optimize.py",
                *candidate_arguments,
            )
        )
        return command


def validate_candidate_program(
    program: CandidateProgram,
    dependency_lock: Path | None,
    package_manifests: Sequence[Path] = (),
) -> dict[str, Any]:
    """Validate visible Candidate source/dependencies and return its identity."""
    entrypoint = program.entrypoint.resolve()
    if not entrypoint.is_file():
        raise CandidatePolicyViolation("Candidate entrypoint is missing")
    try:
        source = entrypoint.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(entrypoint))
    except (OSError, UnicodeDecodeError, SyntaxError) as exc:
        raise CandidatePolicyViolation(f"Candidate source is not valid Python: {exc}") from exc

    forbidden_imports = {"poli", "tdc"}
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    forbidden_source_imports = sorted(imported & forbidden_imports)
    if forbidden_source_imports:
        raise CandidatePolicyViolation(
            "Candidate source imports forbidden oracle packages: "
            + ", ".join(forbidden_source_imports)
        )

    task_slugs = {
        "zaleplon_mpo",
        "deco_hop",
        "drd2_docking",
        "median_2",
        "sitagliptin_mpo",
    }
    mentioned_tasks = sorted(slug for slug in task_slugs if slug in source)
    if mentioned_tasks:
        raise CandidatePolicyViolation(
            "Candidate source mentions hidden Objective slugs: "
            + ", ".join(mentioned_tasks)
        )

    lock_sha256 = None
    if dependency_lock is not None:
        lock = dependency_lock.resolve()
        if not lock.is_file():
            raise CandidatePolicyViolation("Candidate dependency lock is missing")
        lock_text = lock.read_text(encoding="utf-8")
        forbidden_packages = {"poli", "poli-core", "tdc", "pytdc"}
        installed = {
            package
            for line in lock_text.splitlines()
            if (package := _locked_package_name(line)) is not None
        }
        forbidden_installed = sorted(installed & forbidden_packages)
        if forbidden_installed:
            raise CandidatePolicyViolation(
                "Candidate dependency lock contains forbidden oracle packages: "
                + ", ".join(forbidden_installed)
            )
        lock_sha256 = hashlib.sha256(lock_text.encode("utf-8")).hexdigest()

    package_manifest_sha256 = []
    for package_manifest in package_manifests:
        path = package_manifest.resolve()
        if not path.is_file():
            raise CandidatePolicyViolation("Candidate package manifest is missing")
        package_manifest_sha256.append(_sha256_file(path))

    return {
        "entrypoint": entrypoint.name,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "dependency_lock_sha256": lock_sha256,
        "package_manifest_sha256": package_manifest_sha256,
        "python_abi": _candidate_python_abi(program),
    }


def _public_device(device: str) -> str:
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda")
    return device


def _candidate_environment(device: str, scratch_dir: Path) -> dict[str, str]:
    env = dict(os.environ)
    for key in list(env):
        upper = key.upper()
        if (
            upper.endswith("_API_KEY")
            or upper.endswith("_TOKEN")
            or upper.endswith("_SECRET")
            or upper in {"PYTHONHOME", "PYTHONPATH"}
        ):
            env.pop(key, None)
    cpu_cores = env.get("HACO_CPU_CORES", "1")
    if not cpu_cores.isdigit() or int(cpu_cores) < 1:
        cpu_cores = "1"
    env.update(
        {
            "HOME": str(scratch_dir),
            "TMPDIR": str(scratch_dir),
            "XDG_CACHE_HOME": str(scratch_dir / ".cache"),
            "HTTP_PROXY": "http://127.0.0.1:9",
            "HTTPS_PROXY": "http://127.0.0.1:9",
            "ALL_PROXY": "socks5://127.0.0.1:9",
            "NO_PROXY": "",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": cpu_cores,
            "MKL_NUM_THREADS": cpu_cores,
            "OPENBLAS_NUM_THREADS": cpu_cores,
            "PYTHONUNBUFFERED": "1",
        }
    )
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _apptainer_host_environment() -> dict[str, str]:
    """Pass only launcher essentials; Candidate env is defined by --cleanenv/--env."""
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "LANG": "C.UTF-8",
    }


def _bind_spec(source: Path, destination: str, mode: str) -> str:
    return f"{source}:{destination}:{mode}"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_file_stat(path: Path) -> tuple[int, int, int, int]:
    try:
        metadata = path.stat()
    except OSError as exc:
        raise IsolationError(f"formal execution input disappeared: {path.name}") from exc
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
    )


def _cgroup_memory_limit() -> int | None:
    return current_cgroup_limit(
        "memory.max",
        "memory",
        "memory.limit_in_bytes",
    )


def _scratch_summary(scratch_dir: Path, objective: str) -> dict[str, Any]:
    digest = hashlib.sha256()
    file_count = 0
    total_bytes = 0
    for path in sorted(scratch_dir.rglob("*")):
        try:
            metadata = path.lstat()
        except OSError:
            continue
        if stat.S_ISDIR(metadata.st_mode):
            continue
        file_count += 1
        relative = path.relative_to(scratch_dir).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        if stat.S_ISLNK(metadata.st_mode):
            try:
                target = os.readlink(path).encode("utf-8")
            except OSError:
                target = b"<unreadable-link>"
            total_bytes += len(target)
            digest.update(b"<symlink>")
            digest.update(hashlib.sha256(target).digest())
        elif stat.S_ISREG(metadata.st_mode) and metadata.st_nlink == 1:
            total_bytes += metadata.st_size
            try:
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            except OSError:
                digest.update(b"<unreadable>")
        else:
            total_bytes += metadata.st_size
            digest.update(f"<special:{metadata.st_mode}>".encode("ascii"))
    return {
        "objective": objective,
        "files": file_count,
        "bytes": total_bytes,
        "sha256": digest.hexdigest(),
    }


def _locked_package_name(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or stripped.startswith(("#", "-r", "--")):
        return None
    if "#egg=" in stripped:
        raw_name = stripped.split("#egg=", 1)[1].split("&", 1)[0]
    else:
        raw_name = re.split(
            r"(?:===|==|~=|!=|<=|>=|<|>|\s+@\s+|\[)", stripped, maxsplit=1
        )[0]
    normalized = re.sub(r"[-_.]+", "-", raw_name.strip()).lower()
    return normalized or None


def _candidate_site_packages(environment_root: Path) -> tuple[Path, str]:
    candidates = sorted(environment_root.glob("lib/python*/site-packages"))
    if len(candidates) != 1 or not candidates[0].is_dir():
        raise IsolationError("Candidate environment must contain one Python site-packages")
    version_directory = candidates[0].parent.name
    match = re.fullmatch(r"python(\d+\.\d+)", version_directory)
    if match is None:
        raise IsolationError("Candidate environment has an unrecognized Python ABI")
    return candidates[0], match.group(1)


def _candidate_python_abi(program: CandidateProgram) -> str:
    environment_root = program.python_executable.parent.parent.resolve()
    try:
        _, python_abi = _candidate_site_packages(environment_root)
        return python_abi
    except IsolationError:
        return f"{os.sys.version_info.major}.{os.sys.version_info.minor}"


def _terminate_process_group(process: subprocess.Popen[str]) -> None:
    process_group = process.pid
    if process.poll() is None:
        try:
            os.killpg(process_group, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
    # The leader can exit while a Candidate child that ignores SIGTERM remains.
    # Kill the owned process group even after the leader has been reaped.
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        process.wait()
