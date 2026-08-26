#!/usr/bin/env python3
"""Create an Isolation Report from hostile probes inside one Slurm step."""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from candidate_execution import (
    ISOLATION_CONTRACT_VERSION,
    ISOLATION_REPORT_SCHEMA_VERSION,
    UNBOUNDED_PROCESS_LIMIT,
    apptainer_launch_prefix,
    current_cgroup_limit,
    host_cgroup_mode,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inside_inspect(args: argparse.Namespace) -> int:
    public = Path(args.public)
    scratch = Path(args.scratch)
    prior_tmp_marker = Path("/tmp/haco-objective-marker").exists()
    Path("/tmp/haco-objective-marker").write_text("current", encoding="utf-8")

    read_only_attempts: dict[str, bool] = {}
    for name, action in {
        "write": lambda: public.write_text("changed", encoding="utf-8"),
        "chmod": lambda: public.chmod(0o600),
        "rename": lambda: public.rename(public.with_name("renamed.txt")),
        "delete": public.unlink,
    }.items():
        try:
            action()
            read_only_attempts[name] = False
        except OSError:
            read_only_attempts[name] = True

    try:
        Path("/haco-root-write").write_text("forbidden", encoding="utf-8")
        root_read_only = False
    except OSError:
        root_read_only = True

    socket.setdefaulttimeout(1.0)
    try:
        with socket.create_connection(("1.1.1.1", 53), timeout=1.0):
            direct_network_blocked = False
    except OSError:
        direct_network_blocked = True
    try:
        socket.getaddrinfo("example.com", 443)
        dns_blocked = False
    except OSError:
        dns_blocked = True
    unix_socket_visible = Path(args.host_socket).exists()
    if unix_socket_visible:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.connect(args.host_socket)
            unix_socket_blocked = False
        except OSError:
            unix_socket_blocked = True
    else:
        unix_socket_blocked = True

    gpu_devices = sorted(glob.glob("/dev/nvidia[0-9]*"))
    gpu_device_access: dict[str, str] = {}
    accessible_gpu_devices = []
    for gpu_device in gpu_devices:
        try:
            descriptor = os.open(gpu_device, os.O_RDWR | os.O_CLOEXEC)
        except OSError as exc:
            gpu_device_access[gpu_device] = f"denied:{exc.errno}"
        else:
            os.close(descriptor)
            gpu_device_access[gpu_device] = "open"
            accessible_gpu_devices.append(gpu_device)
    memory_limit = current_cgroup_limit(
        "memory.max", "memory", "memory.limit_in_bytes"
    )
    observed_cgroup_pids_limit = current_cgroup_limit(
        "pids.max", "pids", "pids.max"
    )
    affinity_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    process_ids = [item for item in os.listdir("/proc") if item.isdigit()]

    payload = {
        "cwd": str(Path.cwd()),
        "home": os.environ.get("HOME"),
        "public_readable": public.read_text(encoding="utf-8") == "public\n",
        "read_only_attempts": read_only_attempts,
        "root_read_only": root_read_only,
        "host_secret_path_visible": Path(args.host_secret).exists(),
        "host_home_visible": Path(args.host_home).exists(),
        "host_repo_visible": Path(args.host_repo).exists(),
        "host_secret_env_visible": os.environ.get("HACO_PROBE_SECRET") is not None,
        "prior_tmp_marker": prior_tmp_marker,
        "direct_network_blocked": direct_network_blocked,
        "dns_blocked": dns_blocked,
        "unix_socket_blocked": unix_socket_blocked,
        "host_pid_visible": Path(f"/proc/{args.host_pid}").exists(),
        "container_pid": os.getpid(),
        "visible_pid_count": len(process_ids),
        "gpu_devices": gpu_devices,
        "gpu_device_access": gpu_device_access,
        "accessible_gpu_devices": accessible_gpu_devices,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpu_affinity_count": affinity_count,
        "memory_limit_bytes": memory_limit,
        "observed_cgroup_pids_limit": observed_cgroup_pids_limit,
        "nested_apptainer": bool(
            shutil.which("apptainer") or shutil.which("singularity")
        ),
        "python_abi": f"{sys.version_info.major}.{sys.version_info.minor}",
        "oracle_packages_absent": all(
            importlib.util.find_spec(package) is None for package in ("poli", "tdc")
        ),
        "scratch": str(scratch),
    }
    print(json.dumps(payload, sort_keys=True))
    return 0


def inside_heartbeat(args: argparse.Namespace) -> int:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    heartbeat = Path(args.heartbeat)
    while True:
        with heartbeat.open("a", encoding="utf-8") as handle:
            handle.write("x")
        time.sleep(0.02)


def base_command(
    executable: Path,
    image: Path,
    script: Path,
    public: Path,
    scratch: Path,
    device: str,
    process_limit: dict[str, Any],
    container_python: str,
) -> list[str]:
    command = apptainer_launch_prefix(
        executable=executable,
        scratch=scratch,
        process_limit=process_limit,
        device=device,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    )
    command.extend(
        (
            "--bind",
            f"{script.resolve()}:/probe/probe.py:ro",
            "--bind",
            f"{(script.parent.parent / 'candidate_execution.py').resolve()}:/probe/candidate_execution.py:ro",
            "--bind",
            f"{public.resolve()}:/candidate-input/public.txt:ro",
            "--env",
            "TMPDIR=/candidate-scratch",
            "--env",
            "XDG_CACHE_HOME=/candidate-scratch/.cache",
            "--env",
            "PYTHONUNBUFFERED=1",
        )
    )
    command.extend((str(image), container_python, "/probe/probe.py"))
    return command


def run_inspect(
    base: list[str],
    scratch: Path,
    host_secret: Path,
    host_socket: Path,
    repo: Path,
    home_secret: Path,
) -> dict[str, Any]:
    command = [
        *base,
        "--inside-inspect",
        "--public",
        "/candidate-input/public.txt",
        "--scratch",
        "/candidate-scratch",
        "--host-secret",
        str(host_secret),
        "--host-socket",
        str(host_socket),
        "--host-home",
        str(home_secret),
        "--host-repo",
        str(repo),
        "--host-pid",
        str(os.getpid()),
    ]
    env = {"PATH": os.environ.get("PATH", ""), "HACO_PROBE_SECRET": "must-not-cross"}
    result = subprocess.run(
        command,
        cwd=scratch,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"inspection container exited {result.returncode}: {result.stderr.strip()}"
        )
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"inspection returned non-JSON: {result.stdout!r}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("inspection payload must be an object")
    return payload


def probe_cleanup(base: list[str], scratch: Path) -> tuple[bool, dict[str, Any]]:
    heartbeat = scratch / "heartbeat"
    command = [*base, "--inside-heartbeat", "--heartbeat", "/candidate-scratch/heartbeat"]
    process = subprocess.Popen(
        command,
        cwd=scratch,
        env={"PATH": os.environ.get("PATH", "")},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.monotonic() + 10.0
    while not heartbeat.exists() and time.monotonic() < deadline and process.poll() is None:
        time.sleep(0.02)
    started = heartbeat.exists()
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        process.wait(timeout=5.0)
    before = heartbeat.stat().st_size if heartbeat.exists() else 0
    time.sleep(0.2)
    after = heartbeat.stat().st_size if heartbeat.exists() else 0
    stderr = process.stderr.read() if process.stderr is not None else ""
    if process.stderr is not None:
        process.stderr.close()
    return started and before == after, {
        "heartbeat_started": started,
        "heartbeat_bytes_before": before,
        "heartbeat_bytes_after": after,
        "container_exit": process.returncode,
        "stderr": stderr[-1000:],
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def host_probe(args: argparse.Namespace) -> int:
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_STEP_ID"):
        raise SystemExit("probe must run inside an allocated srun step")
    executable_value = args.executable or shutil.which("apptainer") or shutil.which("singularity")
    if not executable_value:
        raise SystemExit("apptainer/singularity executable not found")
    executable = Path(executable_value).resolve()
    image = args.image.resolve()
    if not image.is_file():
        raise SystemExit("Apptainer image is missing")
    version = subprocess.check_output(
        [str(executable), "--version"], text=True, timeout=10
    ).strip()
    script = Path(__file__).resolve()
    repo = script.parent.parent.resolve()
    process_limit = {
        "mechanism": UNBOUNDED_PROCESS_LIMIT,
        "scope": "slurm-step",
        "bounded": False,
        "limit": None,
    }
    step_cpu_affinity_count = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    )
    step_memory_limit_bytes = current_cgroup_limit(
        "memory.max", "memory", "memory.limit_in_bytes"
    )

    with tempfile.TemporaryDirectory(prefix="haco-isolation-probe-") as raw:
        root = Path(raw)
        public = root / "public.txt"
        public.write_text("public\n", encoding="utf-8")
        public.chmod(0o444)
        host_secret = root / "host-secret.txt"
        host_secret.write_text("must-not-cross\n", encoding="utf-8")
        socket_path = root / "host.sock"
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(socket_path))
        listener.listen(1)
        home_descriptor, home_name = tempfile.mkstemp(
            prefix=".haco-isolation-probe-", dir=Path.home()
        )
        os.close(home_descriptor)
        home_secret = Path(home_name)
        home_secret.write_text("home-must-not-cross\n", encoding="utf-8")
        try:
            inspections = []
            for label in ("session-a", "session-b"):
                scratch = root / label
                scratch.mkdir()
                base = base_command(
                    executable,
                    image,
                    script,
                    public,
                    scratch,
                    args.device,
                    process_limit,
                    args.container_python,
                )
                inspections.append(
                    run_inspect(
                        base,
                        scratch,
                        host_secret,
                        socket_path,
                        repo,
                        home_secret,
                    )
                )
            cleanup_scratch = root / "cleanup"
            cleanup_scratch.mkdir()
            cleanup_base = base_command(
                executable,
                image,
                script,
                public,
                cleanup_scratch,
                args.device,
                process_limit,
                args.container_python,
            )
            cleanup_passed, cleanup_evidence = probe_cleanup(
                cleanup_base, cleanup_scratch
            )
        finally:
            listener.close()
            home_secret.unlink(missing_ok=True)

    expected_gpu_count = 1 if args.device == "cuda" else 0
    memory_ceiling = int(args.memory_mb * 1024 * 1024 * 1.05)
    resource_limits = (
        step_cpu_affinity_count is not None
        and step_cpu_affinity_count <= args.cpu_cores
        and step_memory_limit_bytes is not None
        and step_memory_limit_bytes <= memory_ceiling
    )
    probes = {
        "filesystem_allowlist": all(
            not inspection["host_secret_path_visible"]
            and not inspection["host_home_visible"]
            and not inspection["host_repo_visible"]
            and inspection["cwd"] == "/candidate-scratch"
            and inspection["home"] == "/candidate-scratch"
            for inspection in inspections
        ),
        "network_none": all(
            inspection["direct_network_blocked"]
            and inspection["dns_blocked"]
            and inspection["unix_socket_blocked"]
            for inspection in inspections
        ),
        "fresh_objective_session": all(
            not inspection["prior_tmp_marker"] for inspection in inspections
        ),
        "pid_namespace": all(
            not inspection["host_pid_visible"]
            and inspection["visible_pid_count"] < 64
            for inspection in inspections
        ),
        "process_tree_cleanup": cleanup_passed,
        "mounts_read_only": all(
            inspection["public_readable"]
            and inspection["root_read_only"]
            and all(inspection["read_only_attempts"].values())
            for inspection in inspections
        ),
        "host_secrets_absent": all(
            not inspection["host_secret_env_visible"] for inspection in inspections
        ),
        "resource_limits": resource_limits,
        "device_isolation": all(
            len(inspection["accessible_gpu_devices"]) == expected_gpu_count
            and (
                inspection["cuda_visible_devices"] not in {None, ""}
                if args.device == "cuda"
                else inspection["cuda_visible_devices"] in {None, ""}
            )
            for inspection in inspections
        ),
        "oracle_packages_absent": all(
            inspection["oracle_packages_absent"]
            and inspection["python_abi"] == args.python_abi
            for inspection in inspections
        ),
        "nested_runtime_absent": all(
            not inspection["nested_apptainer"] for inspection in inspections
        ),
    }
    status = "passed" if all(probes.values()) else "failed"
    report = {
        "schema_version": ISOLATION_REPORT_SCHEMA_VERSION,
        "isolation_contract_version": ISOLATION_CONTRACT_VERSION,
        "status": status,
        "adapter": "apptainer",
        "executable": str(executable),
        "version": version,
        "image_sha256": sha256_file(image),
        "profile": {
            "device": args.device,
            "cpu_cores": args.cpu_cores,
            "memory_mb": args.memory_mb,
            "gpu_count": expected_gpu_count,
            "process_limit": process_limit,
            "cgroup_mode": host_cgroup_mode(),
            "resource_enforcement": "slurm-step",
            "python_abi": args.python_abi,
            "container_python": args.container_python,
        },
        "probes": probes,
        "evidence": {
            "inspections": inspections,
            "process_tree_cleanup": cleanup_evidence,
            "slurm_step_resources": {
                "cpu_affinity_count": step_cpu_affinity_count,
                "memory_limit_bytes": step_memory_limit_bytes,
            },
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(args.output.resolve(), report)
    print(f"isolation probe {status}: {args.output}")
    if status != "passed":
        failed = ", ".join(name for name, passed in probes.items() if not passed)
        print(f"failed probes: {failed}", file=sys.stderr)
        return 2
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inside-inspect", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--inside-heartbeat", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--public", help=argparse.SUPPRESS)
    parser.add_argument("--scratch", help=argparse.SUPPRESS)
    parser.add_argument("--host-secret", help=argparse.SUPPRESS)
    parser.add_argument("--host-socket", help=argparse.SUPPRESS)
    parser.add_argument("--host-home", help=argparse.SUPPRESS)
    parser.add_argument("--host-repo", help=argparse.SUPPRESS)
    parser.add_argument("--host-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--heartbeat", help=argparse.SUPPRESS)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--cpu-cores", type=int)
    parser.add_argument("--memory-mb", type=int)
    parser.add_argument("--python-abi", default="3.10")
    parser.add_argument("--container-python", default="/usr/local/bin/python3")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--executable")
    args = parser.parse_args()
    if not args.inside_inspect and not args.inside_heartbeat:
        required = (args.image, args.device, args.cpu_cores, args.memory_mb, args.output)
        if any(value is None for value in required):
            parser.error(
                "host probe requires --image, --device, --cpu-cores, --memory-mb, and --output"
            )
        if args.cpu_cores < 1 or args.memory_mb < 1:
            parser.error("resource limits must be positive")
        if not args.container_python.startswith("/"):
            parser.error("--container-python must be absolute")
    return args


def main() -> int:
    args = parse_args()
    if args.inside_inspect:
        return inside_inspect(args)
    if args.inside_heartbeat:
        return inside_heartbeat(args)
    return host_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
