"""Run the frozen thesis benchmark with checkpoints and raw result preservation.

The ``preflight`` command starts no evaluation jobs. Only ``run`` does.
Use a new output directory for each code version; rerunning ``run`` resumes
completed or in-progress jobs in that directory and stops at a failed job.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "evaluation/datasets/mnemos-thesis-dialogues-v1.json"
PLAN = REPO / "docs/THESIS_EVALUATION_ANALYSIS_PLAN_V1.md"
RUBRIC = REPO / "docs/EVALUATION_EVIDENCE_RUBRIC_V01.md"
EXPECTED_HASHES = {
    "dataset_sha256": "B1A4022F30FD936B70F07E84A1136E30D0421C9D5058ACD05D91995D4718EB0D",
    "analysis_plan_sha256": "72404CCBBB02366B544B309BEEDFD1F9D4A3571CCB12E8CABE1CA4BB592C994A",
    "rubric_sha256": "536998CAC99F95AEB7760E24ADE3F5BA7294C6C5BD83A42BB49BF8BA8CD01DEC",
}
API = "http://localhost:8000/api/v1/eval"
MODES = ("full", "history_concat", "vector_only", "open_source", "no_intent", "no_temporal")


def output_directory(raw: str) -> Path:
    """Accept a path quoted for either PowerShell or cmd.exe."""
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("--output-dir must be an absolute path")
    return path.resolve()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def command(*args: str) -> str:
    return subprocess.check_output(args, cwd=REPO, text=True).strip()


def admin_key() -> str:
    for line in (REPO / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("ADMIN_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"\'')
    raise RuntimeError("ADMIN_API_KEY is missing from .env")


def api(method: str, path: str, payload: dict | None = None) -> dict:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        API + path, data=body, method=method,
        headers={"X-Admin-Key": admin_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def container_image(name: str) -> str:
    return command("docker", "inspect", "--format", "{{.Image}}", name)


def container_file_sha256(name: str, path: str) -> str:
    return command("docker", "exec", name, "sha256sum", path).split()[0].upper()


def container_env(name: str) -> dict[str, str]:
    return dict(
        item.split("=", 1) for item in json.loads(command(
            "docker", "inspect", "--format", "{{json .Config.Env}}", name,
        )) if "=" in item
    )


def validate_model_providers(env: dict[str, str]) -> None:
    """Require the explicitly configured providers for the next evaluation."""
    for role in ("EXTRACTION", "INTENT", "CHAT"):
        if env.get(f"{role}_MODEL") != "gpt-6-sol":
            raise RuntimeError(f"{role} model differs from the approved gpt-6-sol configuration")
        if env.get(f"{role}_BASE_URL", "").rstrip("/") != "https://aicentos.com/v1":
            raise RuntimeError(f"{role} endpoint differs from the approved Aicentos configuration")
        if not env.get(f"{role}_API_KEY", "").strip():
            raise RuntimeError(f"{role} credential is missing")
    if env.get("LLM_TIMEOUT") != "180":
        raise RuntimeError("LLM timeout is not 180 seconds")


def runtime_snapshot() -> dict:
    if command("git", "status", "--porcelain"):
        raise RuntimeError("Git worktree is not clean")
    hashes = {
        "dataset_sha256": sha256(DATASET),
        "analysis_plan_sha256": sha256(PLAN),
        "rubric_sha256": sha256(RUBRIC),
    }
    if hashes != EXPECTED_HASHES:
        raise RuntimeError("Frozen dataset, analysis plan, or rubric checksum changed")
    with urllib.request.urlopen("http://localhost:8000/health", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError("API is not healthy")
    if command("docker", "inspect", "--format", "{{.State.Health.Status}}", "mnemos-mem0-baseline-1") != "healthy":
        raise RuntimeError("Mem0 baseline is not healthy")
    api_dataset_hash = container_file_sha256(
        "mnemos-api", "/app/evaluation/datasets/mnemos-thesis-dialogues-v1.json",
    )
    if api_dataset_hash != hashes["dataset_sha256"]:
        raise RuntimeError("API container has a different evaluation dataset")
    for relative_path in (
        "mnemos/core/ingestion/extractor.py", "evaluation/runner.py",
    ):
        if container_file_sha256("mnemos-api", "/app/" + relative_path) != sha256(REPO / relative_path):
            raise RuntimeError(f"API container has outdated code: {relative_path}")
    baseline_source = "evaluation/baselines/mem0_service/app.py"
    if container_file_sha256("mnemos-mem0-baseline-1", "/app/app.py") != sha256(REPO / baseline_source):
        raise RuntimeError("Mem0 baseline container has outdated proxy code")
    registered = api("GET", "/datasets")
    if "mnemos-thesis-dialogues-v1" not in json.dumps(registered, ensure_ascii=False):
        raise RuntimeError("Frozen dataset is not registered in the API")

    env = container_env("mnemos-api")
    validate_model_providers(env)
    baseline_env = container_env("mnemos-mem0-baseline-1")
    if baseline_env.get("MEM0_LLM_MODEL") != env.get("EXTRACTION_MODEL"):
        raise RuntimeError("Mem0 LLM model differs from the extraction model")
    if baseline_env.get("MEM0_EMBEDDING_MODEL") != env.get("EMBEDDING_MODEL"):
        raise RuntimeError("Mem0 embedding model differs from the API embedding model")
    if (
        baseline_env.get("MEM0_UPSTREAM_LLM_BASE_URL") != env.get("EXTRACTION_BASE_URL")
        or baseline_env.get("MEM0_UPSTREAM_LLM_API_KEY") != env.get("EXTRACTION_API_KEY")
    ):
        raise RuntimeError("Mem0 LLM must use the configured extraction provider")
    if (
        baseline_env.get("MEM0_UPSTREAM_EMBEDDING_BASE_URL") != env.get("OPENAI_BASE_URL")
        or baseline_env.get("MEM0_UPSTREAM_EMBEDDING_API_KEY") != env.get("OPENAI_API_KEY")
        or urlparse(baseline_env.get("MEM0_UPSTREAM_EMBEDDING_BASE_URL", "")).hostname != "aihubmix.com"
    ):
        raise RuntimeError("Mem0 embeddings must use the configured AIHubMix provider")
    safe_config = {
        key: env.get(key) for key in (
            "EXTRACTION_MODEL", "CHAT_MODEL", "EMBEDDING_MODEL", "INTENT_MODEL",
            "TOKEN_BUDGET", "MAX_RECALL_RESULTS", "CHAT_CONTEXT_WINDOW_TOKENS",
        )
    }
    for key in ("EXTRACTION_BASE_URL", "CHAT_BASE_URL", "INTENT_BASE_URL", "OPENAI_BASE_URL"):
        safe_config[key + "_HOST"] = urlparse(env.get(key, "")).hostname
    safe_config["MEM0_LLM_BASE_URL_HOST"] = urlparse(
        baseline_env["MEM0_UPSTREAM_LLM_BASE_URL"]
    ).hostname
    safe_config["MEM0_EMBEDDING_BASE_URL_HOST"] = urlparse(
        baseline_env["MEM0_UPSTREAM_EMBEDDING_BASE_URL"]
    ).hostname
    return {
        **hashes,
        "git_commit": command("git", "rev-parse", "HEAD"),
        "api_image_id": container_image("mnemos-api"),
        "baseline_image_id": container_image("mnemos-mem0-baseline-1"),
        "config": safe_config,
    }


def save_manifest(output_dir: Path, data: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    temp = output_dir / "manifest.json.tmp"
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(output_dir / "manifest.json")


def load_manifest(output_dir: Path, runtime: dict) -> dict:
    path = output_dir / "manifest.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["runtime"] != runtime:
            raise RuntimeError("Runtime differs from this output directory's manifest")
        return data
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Output directory is nonempty but has no manifest")
    data = {
        "dataset": "mnemos-thesis-dialogues-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": runtime,
        "runs": {},
    }
    save_manifest(output_dir, data)
    return data


def run(output_dir: Path, data: dict) -> None:
    for round_no in (1, 2, 3):
        for mode in MODES:
            label = f"formal_r{round_no}_{mode}"
            record = data["runs"].get(label)
            if record is None:
                response = api("POST", "/runs", {
                    "dataset": "mnemos-thesis-dialogues-v1",
                    "mode": mode,
                    "wait_after_write": 0.1,
                    "user_concurrency": 1,  # Preserve the original three-round serial protocol.
                })
                record = {
                    "run_id": response["run_id"], "mode": mode,
                    "started_at_utc": datetime.now(timezone.utc).isoformat(),
                    "status": response["status"],
                }
                data["runs"][label] = record
                save_manifest(output_dir, data)
                print(f"started {label} {record['run_id']}", flush=True)
            if record["status"] == "completed":
                result_path = Path(record["result_file"])
                if sha256(result_path) != record["result_sha256"]:
                    raise RuntimeError(f"Saved result changed: {label}")
                continue
            if record["status"] == "failed":
                raise RuntimeError(f"Stopped at failed run: {label}")
            next_report = time.monotonic()
            while True:
                response = api("GET", f"/runs/{record['run_id']}")
                status = response["status"]
                if status in {"completed", "failed"}:
                    result_path = output_dir / f"{label}_{record['run_id']}.json"
                    result_path.write_text(
                        json.dumps(response, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    record.update({
                        "status": status,
                        "result_file": str(result_path.resolve()),
                        "result_sha256": sha256(result_path),
                        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                        "error": response.get("error"),
                    })
                    save_manifest(output_dir, data)
                    print(f"{label} {status}", flush=True)
                    if status == "failed":
                        raise RuntimeError(f"Stopped at failed run: {label}")
                    break
                if time.monotonic() >= next_report:
                    print(f"{label} {status} {datetime.now(timezone.utc).isoformat()}", flush=True)
                    next_report = time.monotonic() + 60
                time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "run", "status"))
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output_dir = output_directory(args.output_dir)
    if args.action == "status":
        data = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        for label, record in data["runs"].items():
            print(label, record["status"], record["run_id"])
        return
    runtime = runtime_snapshot()
    print("Preflight passed; dataset and runtime checksums match.", flush=True)
    if args.action == "run":
        data = load_manifest(output_dir, runtime)
        run(output_dir, data)


if __name__ == "__main__":
    main()
