"""Single-round, review-gated comparison; preserve the three-round protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts import run_thesis_formal as formal  # noqa: E402
from scripts.prepare_memory_eval_review import prepare  # noqa: E402
from scripts.thesis_five_users import build_subset  # noqa: E402

REDUCED_PLAN = REPO / "docs/THESIS_EVALUATION_REDUCED_PLAN_V1.md"
CONCURRENCY_PLAN = REPO / "docs/THESIS_EVALUATION_CONCURRENCY5_V1.md"
USER_CONCURRENCY = 5
MODES = formal.MODES
FIVE_USER_DATASET = REPO / "evaluation/datasets/mnemos-thesis-dialogues-five-users-v1.json"
FIVE_USER_PLAN = REPO / "docs/THESIS_EVALUATION_FIVE_USERS_V1.md"
FIVE_USER_DATASET_SHA256 = "DA1785F425D26F9BD0C728BDEA1726B7169C3CC2B203810C916AA90F3F0555A9"


def evaluation_profile(name: str = "ten-users") -> dict:
    if name not in {"ten-users", "five-users"}:
        raise ValueError("Unknown evaluation profile")
    if name == "five-users":
        if formal.sha256(FIVE_USER_DATASET) != FIVE_USER_DATASET_SHA256:
            raise RuntimeError("Frozen five-user dataset changed")
        raw = json.loads(FIVE_USER_DATASET.read_text(encoding="utf-8"))
        parent = json.loads(formal.DATASET.read_text(encoding="utf-8"))
        if raw != build_subset(parent):
            raise RuntimeError("Five-user dataset differs from the exact original subset")
        dataset, plan, users = FIVE_USER_DATASET, FIVE_USER_PLAN, 5
    else:
        dataset, plan, users = formal.DATASET, REDUCED_PLAN, 10
        raw = json.loads(dataset.read_text(encoding="utf-8"))
    return {
        "name": name, "dataset": dataset.stem,
        "dataset_path": dataset, "plan_path": plan,
        "user_ids": sorted({q["user_id"] for q in raw["queries"]}),
        "users": users, "queries_per_mode": users * 6, "writes_per_mode": users * 12,
        "denominators": {"answer_correct": users * 6, "correct_abstention": users,
                         "correct_source": users * 5, "stale_fact_used": users * 2},
        "thresholds": {"answer_correct": users * 6 * 4 // 5,
                       "correct_abstention": users * 4 // 5,
                       "correct_source": (users * 5 * 9 + 9) // 10,
                       "stale_fact_used": users * 2 // 10},
    }


def manifest_profile(data: dict) -> dict:
    name = data.get("profile", "five-users" if data.get("dataset") == FIVE_USER_DATASET.stem else "ten-users")
    profile = evaluation_profile(name)
    if data.get("dataset", profile["dataset"]) != profile["dataset"]:
        raise ValueError("Manifest dataset differs from its evaluation profile")
    return profile


def docker_command() -> str:
    candidate = shutil.which("docker")
    if candidate:
        return candidate
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    for path in (
        local / "Programs/DockerDesktop/resources/bin/docker.exe",
        Path("C:/Program Files/Docker/Docker/resources/bin/docker.exe"),
    ):
        if path.is_file():
            return str(path)
    raise RuntimeError("Docker CLI was not found")


def docker(*args: str, input_text: str | None = None) -> str:
    return subprocess.check_output(
        [docker_command(), *args], input=input_text, cwd=REPO,
        text=True, encoding="utf-8",
    ).strip()


def container_env(name: str) -> dict[str, str]:
    return dict(item.split("=", 1) for item in json.loads(docker(
        "inspect", "--format", "{{json .Config.Env}}", name,
    )) if "=" in item)


def source_files(profile: str = "ten-users") -> list[Path]:
    extra = [FIVE_USER_DATASET, FIVE_USER_PLAN] if profile == "five-users" else []
    return sorted(
        [path for directory in ("mnemos", "evaluation", "scripts", "alembic")
         for path in (REPO / directory).rglob("*.py")]
        + [formal.DATASET, formal.PLAN, formal.RUBRIC, REDUCED_PLAN, CONCURRENCY_PLAN,
           REPO / "Dockerfile", REPO / "docker-compose.yml", REPO / "pyproject.toml",
           REPO / "docs/EVALUATION.md"] + extra
    )


def container_hashes(name: str, relative_paths: list[str]) -> dict[str, str]:
    code = (
        "import hashlib,json,sys; from pathlib import Path; "
        "paths=json.load(sys.stdin); "
        "print(json.dumps({p:hashlib.sha256((Path('/app')/p).read_bytes()).hexdigest().upper() "
        "for p in paths}))"
    )
    return json.loads(docker(
        "exec", "-i", name, "python", "-c", code,
        input_text=json.dumps(relative_paths),
    ))


def runtime_snapshot(profile: str = "ten-users") -> dict:
    frozen = {key: formal.sha256(path) for key, path in (
        ("dataset_sha256", formal.DATASET), ("analysis_plan_sha256", formal.PLAN),
        ("rubric_sha256", formal.RUBRIC),
    )}
    if frozen != formal.EXPECTED_HASHES:
        raise RuntimeError("Frozen dataset, original plan, or rubric changed")
    scope = evaluation_profile(profile)
    sources = {str(p.relative_to(REPO)).replace("\\", "/"): formal.sha256(p)
               for p in source_files(profile)}
    dataset_paths = {path.relative_to(REPO).as_posix() for path in (formal.DATASET, scope["dataset_path"])}
    application_paths = [p for p in sources if p.startswith(("mnemos/", "evaluation/"))
                         and (p.endswith(".py") or p in dataset_paths)]
    for container in ("mnemos-api", "mnemos-worker", "mnemos-queue-recovery", "mnemos-scheduler"):
        actual = container_hashes(container, application_paths)
        mismatch = [p for p in application_paths if actual.get(p) != sources[p]]
        if mismatch:
            raise RuntimeError(f"Outdated code in {container}: {mismatch[:5]}")
    with urllib.request.urlopen("http://localhost:8000/health", timeout=10) as response:
        if response.status != 200:
            raise RuntimeError("API is not healthy")
    baseline = "mnemos-mem0-baseline-1"
    if docker("inspect", "--format", "{{.State.Health.Status}}", baseline) != "healthy":
        raise RuntimeError("Mem0 baseline is not healthy")
    if container_hashes(baseline, ["app.py"])["app.py"] != formal.sha256(
        REPO / "evaluation/baselines/mem0_service/app.py"
    ):
        raise RuntimeError("Mem0 wrapper code differs")
    env = container_env("mnemos-api")
    shared_keys = [key for key in env if key.startswith((
        "EXTRACTION_", "CHAT_", "INTENT_", "OPENAI_", "EMBEDDING_",
    )) or key in {"LLM_TIMEOUT", "TOKEN_BUDGET", "MAX_RECALL_RESULTS"}]
    for container in ("mnemos-worker", "mnemos-queue-recovery", "mnemos-scheduler"):
        other_env = container_env(container)
        if any(other_env.get(key) != env[key] for key in shared_keys):
            raise RuntimeError(f"Model configuration differs in {container}")
    formal.validate_model_providers(env)
    baseline_env = container_env(baseline)
    for baseline_key, api_key in (
        ("MEM0_LLM_MODEL", "EXTRACTION_MODEL"),
        ("MEM0_EMBEDDING_MODEL", "EMBEDDING_MODEL"),
        ("MEM0_UPSTREAM_LLM_BASE_URL", "EXTRACTION_BASE_URL"),
        ("MEM0_UPSTREAM_LLM_API_KEY", "EXTRACTION_API_KEY"),
        ("MEM0_UPSTREAM_EMBEDDING_BASE_URL", "OPENAI_BASE_URL"),
        ("MEM0_UPSTREAM_EMBEDDING_API_KEY", "OPENAI_API_KEY"),
    ):
        if baseline_env.get(baseline_key) != env.get(api_key):
            raise RuntimeError(f"Mem0 configuration differs: {baseline_key}")
    if scope["dataset"] not in formal.api("GET", "/datasets").get("datasets", []):
        raise RuntimeError("Dataset is not registered")
    safe_config = {k: v for k, v in env.items() if k in {
        "EXTRACTION_MODEL", "EXTRACTION_BASE_URL", "EXTRACTION_REASONING_EFFORT",
        "CHAT_MODEL", "CHAT_BASE_URL", "INTENT_MODEL", "INTENT_BASE_URL", "OPENAI_BASE_URL",
        "EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS", "TOKEN_BUDGET", "MAX_RECALL_RESULTS",
        "CHAT_CONTEXT_WINDOW_TOKENS", "LLM_TIMEOUT",
        "CHAT_TOKEN_COUNTER", "CHAT_TOKENIZER_MODEL", "CHAT_RESPONSE_RESERVE_TOKENS",
    }}
    # Only the digest is retained; raw environment values may contain credentials.
    env_digest = hashlib.sha256(json.dumps(
        {"api": env, "baseline": baseline_env}, sort_keys=True,
    ).encode()).hexdigest()
    versions = json.loads(docker(
        "exec", "mnemos-api", "python", "-c",
        "import importlib.metadata as m,json,sys; "
        "print(json.dumps({'python':sys.version, 'packages':"
        "{p:m.version(p) for p in ('openai','sqlalchemy','asyncpg','pydantic','fastapi')}}))",
    ))
    protocol = json.loads(docker(
        "exec", "mnemos-api", "python", "-c",
        "import json; from mnemos.config.settings import settings; "
        "from evaluation.runner import recall_options_for_mode; "
        "print(json.dumps({'version':'shared-evidence-v2', 'evidence_limit':settings.token_budget, "
        "'counter':settings.chat_token_counter, 'response_reserve':settings.chat_response_reserve_tokens, "
        "'no_intent':recall_options_for_mode('no_intent')}))",
    ))
    return {
        "evaluation_protocol": protocol,
        "frozen_hashes": frozen, "reduced_plan_sha256": formal.sha256(REDUCED_PLAN),
        "concurrency_plan_sha256": formal.sha256(CONCURRENCY_PLAN),
        "evaluation_scope": {k: v for k, v in scope.items() if k not in {"dataset_path", "plan_path"}},
        "profile_dataset_sha256": formal.sha256(scope["dataset_path"]),
        "profile_plan_sha256": formal.sha256(scope["plan_path"]),
        "execution_settings": {"user_concurrency": USER_CONCURRENCY, "scheduling": "per_user"},
        "source_hashes": sources, "safe_config": safe_config,
        "environment_fingerprint": env_digest,
        "runtime_versions": versions,
        "git_base_commit": formal.command("git", "rev-parse", "HEAD"),
        "git_status": formal.command("git", "status", "--porcelain", "--untracked-files=no"),
        "image_ids": {name: docker("inspect", "--format", "{{.Image}}", name) for name in (
            "mnemos-api", "mnemos-worker", "mnemos-queue-recovery", "mnemos-scheduler", baseline,
        )},
    }


def load_manifest(output_dir: Path, runtime: dict) -> dict:
    scope = runtime.get("evaluation_scope") or evaluation_profile()
    path = output_dir / "manifest.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["runtime"] != runtime:
            raise RuntimeError("Runtime or source changed; use a new output directory")
        if data.get("execution_settings") != runtime["execution_settings"]:
            raise RuntimeError("Scheduling differs; use a new output directory")
        return data
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("Nonempty output directory without a manifest")
    output_dir.mkdir(parents=True, exist_ok=True)
    for relative in runtime["source_hashes"]:
        destination = output_dir / "source_snapshot" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / relative, destination)
    data = {
        "protocol": ("five-users-v1-user-concurrency5-v1" if scope["name"] == "five-users"
                     else "reduced-v1-user-concurrency5-v1"), "is_original_three_round_formal": False,
        "profile": scope["name"], "selected_user_ids": scope["user_ids"],
        "execution_settings": dict(runtime["execution_settings"]),
        "dataset": scope["dataset"], "planned_queries": scope["queries_per_mode"] * len(MODES),
        "queries_per_mode": scope["queries_per_mode"], "writes_per_mode": scope["writes_per_mode"],
        "quality_denominators": scope["denominators"], "quality_thresholds": scope["thresholds"],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "runtime": runtime, "runs": {}, "full_gate": None,
        "original_eval_fingerprints": eval_fingerprints(),
    }
    formal.save_manifest(output_dir, data)
    return data


def eval_fingerprints() -> dict[str, str]:
    code = """import asyncio, json
from sqlalchemy import text
from mnemos.storage.database import AsyncSessionLocal
async def main():
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(text(
            'SELECT run_id, md5(row_to_json(evaluation_runs)::text) FROM evaluation_runs ORDER BY run_id'
        ))).all()
        print(json.dumps({str(key): value for key, value in rows}))
asyncio.run(main())
"""
    return json.loads(docker("exec", "mnemos-api", "python", "-c", code))


def collect(output_dir: Path, data: dict, mode: str) -> bool:
    record = data["runs"][mode]
    payload = formal.api("GET", "/runs/" + record["run_id"])
    record["status"] = payload["status"]
    if payload["status"] in {"completed", "failed"}:
        path = output_dir / f"{mode}_{record['run_id']}.json"
        if path.exists():
            if formal.sha256(path) != record["result_sha256"]:
                raise RuntimeError("Saved raw result changed")
        else:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            record.update(result_file=str(path), result_sha256=formal.sha256(path))
            if (payload.get("result") or {}).get("query_results"):
                prepare(path, output_dir / f"{mode}_review_template.csv", manifest_profile(data)["dataset_path"])
        record["finished_at_utc"] = payload.get("finished_at")
        current_fingerprints = eval_fingerprints()
        data["original_eval_records_unchanged"] = all(
            current_fingerprints.get(key) == value
            for key, value in data["original_eval_fingerprints"].items()
        )
        if not data["original_eval_records_unchanged"]:
            formal.save_manifest(output_dir, data)
            raise RuntimeError("An original evaluation record changed")
    formal.save_manifest(output_dir, data)
    return payload["status"] in {"completed", "failed"}


def run_mode(output_dir: Path, data: dict, mode: str) -> None:
    record = data["runs"].get(mode)
    if record is None:
        if any(r["status"] == "running" for r in formal.api("GET", "/runs")):
            raise RuntimeError("Another evaluation is running; do not start a concurrent replay")
        # Save intent before POST; an uncertain response must not cause another POST.
        data["runs"][mode] = {"status": "submitting", "mode": mode}
        formal.save_manifest(output_dir, data)
        response = formal.api("POST", "/runs", {
            "dataset": data["dataset"], "mode": mode, "wait_after_write": 0.1,
            "user_concurrency": USER_CONCURRENCY,
        })
        record = data["runs"][mode]
        record.update(run_id=response["run_id"], status=response["status"],
                      started_at_utc=response.get("started_at"))
        formal.save_manifest(output_dir, data)
        print(f"Started {mode}: {record['run_id']}", flush=True)
    if "run_id" not in record:
        raise RuntimeError("Prior submission has an unknown outcome; reconcile before continuing")
    while not collect(output_dir, data, mode):
        print(f"Running {mode}: {record['run_id']}", flush=True)
        time.sleep(20)
    if record["status"] == "failed":
        raise RuntimeError(f"Evaluation failed; preserved {mode}: {record['run_id']}")
    print(f"Saved {mode}: {record['result_file']}", flush=True)


def validate_full_review(data: dict, review: dict, payload: dict, queries: list[dict]) -> dict:
    profile = manifest_profile(data)
    expected_count = profile["queries_per_mode"]
    record = data["runs"].get("full", {})
    result = payload.get("result") or {}
    rows = result.get("query_results") or []
    if record.get("status") != "completed" or len(rows) != expected_count or not all(r.get("success") is True for r in rows):
        raise ValueError(f"full must have {expected_count} successful query executions")
    if any(not isinstance(r.get("answer"), str) or not r["answer"].strip() for r in rows):
        raise ValueError("Every reviewed answer must be nonempty")
    if profile["name"] == "five-users":
        frozen_queries = json.loads(profile["dataset_path"].read_text(encoding="utf-8"))["queries"]
        if queries != frozen_queries or payload.get("dataset") != profile["dataset"]:
            raise ValueError("Review does not cover the exact fixed five-user dataset")
    if review.get("run_id") != record.get("run_id") or review.get("result_sha256") != record.get("result_sha256"):
        raise ValueError("Review does not match the saved full result")
    if not review.get("reviewer") or review.get("review_type") not in {"ai_precheck", "human"}:
        raise ValueError("Review must identify its reviewer and type")
    cases = review.get("cases", {})
    expected = {q["query_id"]: q for q in queries}
    answers = {r["query_id"]: r for r in rows}
    if len(expected) != expected_count or len(answers) != expected_count or set(cases) != set(expected) or set(answers) != set(expected):
        raise ValueError(f"All {expected_count} cases must be reviewed exactly once")
    counts = {"answer_correct": 0, "correct_abstention": 0, "correct_source": 0, "stale_fact_used": 0}
    for qid, query in expected.items():
        case = cases[qid]
        if case.get("answer_sha256") != hashlib.sha256(answers[qid]["answer"].encode()).hexdigest():
            raise ValueError(f"Review answer mismatch: {qid}")
        if case.get("needs_adjudication") is not False or not case.get("reason"):
            raise ValueError(f"Incomplete adjudication: {qid}")
        for key in ("answer_correct", "stale_fact_used", "unsupported_detail"):
            if type(case.get(key)) is not bool:
                raise ValueError(f"Missing boolean {key}: {qid}")
        counts["answer_correct"] += case["answer_correct"]
        if query.get("expected_abstention"):
            if case.get("correct_source") is not None:
                raise ValueError(f"Abstention source must be null: {qid}")
            counts["correct_abstention"] += case["answer_correct"]
        else:
            if type(case.get("correct_source")) is not bool:
                raise ValueError(f"Missing source verdict: {qid}")
            counts["correct_source"] += case["correct_source"]
        if query["scenario"] in {"conflict", "update"}:
            counts["stale_fact_used"] += case["stale_fact_used"]
    thresholds = profile["thresholds"]
    return {
        **counts, "passed": counts["answer_correct"] >= thresholds["answer_correct"]
        and counts["correct_abstention"] >= thresholds["correct_abstention"]
        and counts["correct_source"] >= thresholds["correct_source"]
        and counts["stale_fact_used"] <= thresholds["stale_fact_used"],
        "profile": profile["name"], "denominators": profile["denominators"], "thresholds": thresholds,
        "reviewer": review["reviewer"], "review_type": review["review_type"],
        "independent_human_review_completed": review.get("independent_human_review_completed") is True
        and review["review_type"] == "human",
    }


def main(*, default_profile: str = "ten-users") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "full", "remaining", "status", "collect"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile", choices=("ten-users", "five-users"), default=default_profile)
    args = parser.parse_args()
    output_dir = formal.output_directory(args.output_dir)
    if args.action in {"status", "collect"}:
        data = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        for mode, record in data["runs"].items():
            if args.action == "collect" and record.get("run_id"):
                collect(output_dir, data, mode)
            print(mode, record["status"], record.get("run_id", "unknown"))
        return
    runtime = runtime_snapshot(args.profile)
    print("Preflight passed: deployed code, dataset, Aicentos provider and baseline match.", flush=True)
    if args.action == "preflight":
        return
    data = load_manifest(output_dir, runtime)
    if args.action == "full":
        run_mode(output_dir, data, "full")
        print("Full saved. Semantic review is required before remaining modes.", flush=True)
        return
    record = data["runs"].get("full", {})
    path = Path(record.get("result_file", ""))
    if not path.is_file() or formal.sha256(path) != record.get("result_sha256"):
        raise RuntimeError("Saved full result is missing or changed")
    review_path = output_dir / "full_review.json"
    gate = validate_full_review(
        data, json.loads(review_path.read_text(encoding="utf-8")),
        json.loads(path.read_text(encoding="utf-8")),
        json.loads(manifest_profile(data)["dataset_path"].read_text(encoding="utf-8"))["queries"],
    )
    data["full_gate"] = {**gate, "review_sha256": formal.sha256(review_path)}
    formal.save_manifest(output_dir, data)
    if not gate["passed"]:
        raise RuntimeError("Full failed quality thresholds; no further modes were started")
    for mode in MODES[1:]:
        if runtime_snapshot(args.profile) != runtime:
            raise RuntimeError("Runtime changed between modes")
        run_mode(output_dir, data, mode)


if __name__ == "__main__":
    main()
