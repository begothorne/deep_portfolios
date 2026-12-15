#!/usr/bin/env python3
"""Run deep_portfolios experiments remotely on Google Colab via Colab CLI.

This script can be executed:
1. Locally: to orchestrate session creation, file transfer, execution, and downloading
   results using the `colab` CLI.
   Example:
       python colab/run_colab.py --gpu L4 --experiment mlp

2. Remotely via `colab run`: as an ephemeral job entrypoint.
   Example:
       colab run --gpu L4 colab/run_colab.py -- --experiment mlp
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


def is_running_in_colab() -> bool:
    """Detect whether current process is running inside Google Colab."""
    return Path("/content").exists() and (
        "COLAB_GPU" in os.environ
        or "GCS_READ_CACHE" in os.environ
        or Path("/opt/bin/nvidia_smi").exists()
        or (Path.cwd().resolve() == Path("/content").resolve())
    )


def run_cmd(
    cmd: list[str] | str,
    check: bool = True,
    shell: bool = False,
    verbose: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a shell command with real-time stdout/stderr streaming."""
    if verbose:
        print(f"--> Running: {cmd if isinstance(cmd, str) else ' '.join(cmd)}")
    return subprocess.run(
        cmd,
        check=check,
        shell=shell,
        text=True,
    )


def remote_in_colab_workflow(experiment: str, seed: int) -> None:
    """Workflow executed when running directly on the Colab VM."""
    print(f"=== Running experiment '{experiment}' inside Colab ===")
    repo_root = Path("/content/deep_portfolios")
    if not repo_root.exists():
        # Check if current directory has the code
        if Path("code/run_mlp.py").exists():
            repo_root = Path.cwd()
        else:
            print("Cloning repository from GitHub...")
            run_cmd(["git", "clone", "https://github.com/begothorne/deep_portfolios.git", str(repo_root)])

    script = repo_root / "code" / f"run_{experiment}.py"
    if not script.exists():
        raise FileNotFoundError(f"Experiment script not found: {script}")

    run_cmd([sys.executable, str(script), "--seed", str(seed)], check=True)
    print("=== Colab remote execution completed ===")


def local_orchestrator_workflow(args: argparse.Namespace) -> None:
    """Workflow executed locally to drive the Colab CLI."""
    colab_bin = shutil.which("colab")
    if not colab_bin:
        sys.exit(
            "Error: 'colab' CLI not found in PATH.\n"
            "Please ensure google-colab-cli is installed (e.g. `pip install google-colab-cli` or activate its conda env)."
        )

    # Subcommands / quick actions
    if args.stop:
        print(f"Stopping Colab session '{args.session}'...")
        run_cmd([colab_bin, "stop", "-s", args.session], check=False)
        return

    if args.status:
        run_cmd([colab_bin, "status", "-s", args.session])
        return

    if args.url:
        run_cmd([colab_bin, "url", "-s", args.session])
        return

    repo_root = Path(__file__).resolve().parents[1]
    session = args.session
    gpu = args.gpu
    experiment = args.experiment

    step_timings: list[tuple[str, float]] = []
    total_start = time.time()

    def record_step(name: str, duration: float) -> None:
        step_timings.append((name, duration))

    print(f"=== [{time.strftime('%T')}] 1. Checking Colab account usage ===")
    t0 = time.time()
    run_cmd([colab_bin, "usage"], check=False)

    # Check active sessions
    check_sessions = subprocess.run([colab_bin, "sessions"], capture_output=True, text=True)
    session_exists = session in check_sessions.stdout
    record_step("Auth & session check", time.time() - t0)

    if not session_exists:
        new_cmd = [colab_bin]
        if args.verbose:
            new_cmd.append("--logtostderr")
        new_cmd.extend(["new", "-s", session])
        if args.cpu:
            target_label = "CPU"
        elif args.tpu:
            new_cmd.extend(["--tpu", args.tpu])
            target_label = f"TPU: {args.tpu}"
        else:
            new_cmd.extend(["--gpu", gpu])
            target_label = f"GPU: {gpu}"

        print(f"\n=== [{time.strftime('%T')}] 2. Provisioning session '{session}' ({target_label}) ===")
        t0 = time.time()
        res = subprocess.run(new_cmd)
        if res.returncode != 0:
            sys.exit(f"Failed to create session with {target_label}. Check your quota or try --cpu / --tpu v5e1.")
        prov_time = time.time() - t0
        print(f"--> Provisioning completed in {prov_time:.1f}s.")
        record_step(f"VM provisioning ({target_label})", prov_time)
    else:
        print(f"Reusing existing session '{session}'.")
        record_step("VM provisioning (reused)", 0.0)

    try:
        print(f"\n=== [{time.strftime('%T')}] 3. Verifying hardware environment ===")
        t0 = time.time()
        if not args.cpu and not args.tpu:
            run_cmd(f'echo "!nvidia-smi" | {colab_bin} exec --timeout 0 -s {session}', shell=True)
        else:
            run_cmd(f'echo "import torch; print(f\'CUDA available: {torch.cuda.is_available()}\')" | {colab_bin} exec --timeout 0 -s {session}', shell=True)
        record_step("Hardware verification", time.time() - t0)

        print(f"\n=== [{time.strftime('%T')}] 4. Packaging and uploading local workspace ===")
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp_file:
            tar_path = Path(tmp_file.name)

        try:
            with tarfile.open(tar_path, "w:gz") as tar:
                for item in ["code", "notebooks", "README.md"]:
                    item_path = repo_root / item
                    if item_path.exists():
                        tar.add(item_path, arcname=item)

            remote_tar = "/content/deep_portfolios.tar.gz"
            print(f"Uploading archive to {remote_tar}...")
            run_cmd([colab_bin, "upload", "-s", session, str(tar_path), remote_tar])

            print("Extracting workspace on remote Colab VM...")
            unpack_cmd = (
                f'echo "!rm -rf /content/deep_portfolios && '
                f'mkdir -p /content/deep_portfolios && '
                f'tar -xzf {remote_tar} -C /content/deep_portfolios" | {colab_bin} exec --timeout 0 -s {session}'
            )
            run_cmd(unpack_cmd, shell=True)
        finally:
            if tar_path.exists():
                tar_path.unlink()
        upload_time = time.time() - t0
        print(f"--> Workspace sync completed in {upload_time:.1f}s.")
        record_step("Workspace sync & unpack", upload_time)

        print(f"\n=== [{time.strftime('%T')}] 5. Running experiment '{experiment}' on remote VM ===")
        t0 = time.time()
        env_prefix = ""
        if args.tpu:
            env_prefix = "DEVICE=tpu "
            run_cmd(
                f'echo "!python -c \'import torch_tpu\' 2>/dev/null || pip install -q torch_tpu" | {colab_bin} exec --timeout 0 -s {session}',
                shell=True,
            )
        elif args.cpu:
            env_prefix = "DEVICE=cpu "

        exec_cmd = (
            f'echo "!cd /content/deep_portfolios && {env_prefix}python code/run_{experiment}.py --seed {args.seed}" | '
            f'{colab_bin} exec --timeout 0 -s {session}'
        )
        run_cmd(exec_cmd, shell=True)
        exec_time = time.time() - t0
        print(f"--> Experiment execution completed in {exec_time:.1f}s.")
        record_step(f"Experiment execution ({experiment})", exec_time)

        if not args.no_download:
            print(f"\n=== [{time.strftime('%T')}] 6. Downloading results & session log ===")
            t0 = time.time()
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            remote_zip = f"/content/results_{experiment}_seed{args.seed}_{timestamp}.zip"
            zip_cmd = f'echo "!cd /content/deep_portfolios && zip -r {remote_zip} results/" | {colab_bin} exec --timeout 0 -s {session}'
            run_cmd(zip_cmd, shell=True)

            experiments_dir = repo_root / "experiments"
            experiments_dir.mkdir(parents=True, exist_ok=True)
            local_zip = experiments_dir / f"results_{experiment}_seed{args.seed}_{timestamp}.zip"

            print(f"Downloading to {local_zip}...")
            run_cmd([colab_bin, "download", "-s", session, remote_zip, str(local_zip)])
            results_dir = experiments_dir / local_zip.stem
            results_dir.mkdir(parents=True, exist_ok=True)
            shutil.unpack_archive(local_zip, results_dir)

            # Export Colab's native session event history
            log_file = experiments_dir / f"colab_{experiment}_session_log.md"
            print(f"Exporting Colab session event log to {log_file}...")
            subprocess.run([colab_bin, "log", "-s", session, "-o", str(log_file)], check=False)

            download_time = time.time() - t0
            print(f"--> Results download & extraction completed in {download_time:.1f}s.")
            record_step("Download & log export", download_time)

        total_duration = time.time() - total_start
        print("\n========================================================")
        print("                   EXECUTION TIMING SUMMARY             ")
        print("========================================================")
        for name, dur in step_timings:
            print(f"{name:<35} : {dur:5.1f}s")
        print("--------------------------------------------------------")
        print(f"{'Total elapsed time':<35} : {total_duration:5.1f}s (~{int(total_duration // 60)}m {int(total_duration % 60)}s)")
        print("========================================================")
        print(f"=== Experiment '{experiment}' finished successfully! ===")

    finally:
        if not args.keep:
            print(f"Stopping session '{session}' to release GPU compute units...")
            run_cmd([colab_bin, "stop", "-s", session], check=False)
        else:
            print(f"Session '{session}' is still running (--keep was passed).")
            print(f"Stop when finished: colab stop -s {session}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deep_portfolios experiments remotely on Google Colab using Colab CLI."
    )
    parser.add_argument(
        "-e",
        "--experiment",
        choices=["mlp", "attention"],
        default="mlp",
        help="Experiment to run (default: mlp)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed passed to the experiment (default: 42)",
    )
    parser.add_argument(
        "-g",
        "--gpu",
        default="L4",
        help="GPU accelerator (default: L4; e.g. L4, T4, A100)",
    )
    parser.add_argument(
        "--tpu",
        default=None,
        help="TPU accelerator (e.g. v5e1, v6e1)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Run on CPU runtime instead of GPU/TPU",
    )
    parser.add_argument(
        "-s",
        "--session",
        default="deep-portfolios",
        help="Colab session name (default: deep-portfolios)",
    )
    parser.add_argument(
        "-k",
        "--keep",
        action="store_true",
        help="Keep Colab session running after experiment finishes",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable extended debug logging from Colab CLI (default: False)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download results archive after execution",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Check session status and exit",
    )
    parser.add_argument(
        "--url",
        action="store_true",
        help="Print browser URL to attach to session and exit",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop session and exit",
    )

    args = parser.parse_args()

    if is_running_in_colab():
        remote_in_colab_workflow(args.experiment, args.seed)
    else:
        local_orchestrator_workflow(args)


if __name__ == "__main__":
    main()
