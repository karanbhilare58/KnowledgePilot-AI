"""Measure concurrent requests and clean worker restart on the current host.

The benchmark deliberately uses one PiiDlpClient and therefore one worker
process. The client serializes its JSONL request/response protocol with a lock;
the measured request latency includes caller queueing at that lock.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.security.pii_dlp import PiiDlpClient
from experiments.security.evaluate_pii_synthetic import (
    DEFAULT_DATASET,
    ROOT,
    load_cases,
    write_report,
)

DEFAULT_OUTPUT = ROOT / "experiments/security/pii_worker_load_test.json"


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return round(ordered[index], 3)


def run_benchmark(
    *, dataset_path: Path, output_path: Path, request_count: int, concurrency: int
) -> dict[str, Any]:
    if request_count < 1 or request_count > 10_000:
        raise ValueError("request_count must be between 1 and 10000")
    if concurrency < 1 or concurrency > 128:
        raise ValueError("concurrency must be between 1 and 128")
    cases, dataset_sha256 = load_cases(dataset_path)
    requests = [cases[index % len(cases)] for index in range(request_count)]

    startup_started = time.perf_counter()
    with PiiDlpClient(project_root=ROOT, startup_timeout_seconds=120) as client:
        startup_ms = (time.perf_counter() - startup_started) * 1000
        client.analyze(requests[0].text, surface="standalone")

        def send_request(index: int) -> dict[str, Any]:
            case = requests[index]
            started = time.perf_counter()
            try:
                result = client.analyze(case.text, surface="standalone")
                return {
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "error": None,
                    "entity_count": result.entity_count,
                }
            except Exception as exc:  # noqa: BLE001 - report type only, never fixture text
                return {
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "error": type(exc).__name__,
                    "entity_count": None,
                }

        load_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            outcomes = list(executor.map(send_request, range(request_count)))
        wall_ms = (time.perf_counter() - load_started) * 1000
        engine_version = client.engine_version
        model = client.model

    restart_started = time.perf_counter()
    with PiiDlpClient(project_root=ROOT, startup_timeout_seconds=120) as restarted_client:
        restart_result = restarted_client.analyze(requests[0].text, surface="standalone")
        restart_success = restart_result.surface == "standalone"
    restart_ms = (time.perf_counter() - restart_started) * 1000

    latencies = [float(item["latency_ms"]) for item in outcomes]
    errors = [item["error"] for item in outcomes if item["error"] is not None]
    report = {
        "benchmark_id": "pii-single-worker-concurrency-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset": {
            "id": "pii-synthetic-en-in-v1",
            "sha256": dataset_sha256,
            "case_count": len(cases),
            "synthetic": True,
        },
        "runtime": {
            "engine": "presidio",
            "presidio_version": engine_version,
            "model": model,
            "worker_process_count": 1,
            "configured_concurrency": concurrency,
            "requests": request_count,
            "worker_startup_ms": round(startup_ms, 3),
            "fresh_worker_restart_ms": round(restart_ms, 3),
            "fresh_worker_restart_passed": restart_success,
            "wall_time_ms": round(wall_ms, 3),
            "throughput_requests_per_second": round(request_count / (wall_ms / 1000), 3)
            if wall_ms > 0
            else None,
            "request_latency_ms": {
                "mean": round(statistics.fmean(latencies), 3) if latencies else None,
                "p50": percentile(latencies, 0.50),
                "p95": percentile(latencies, 0.95),
                "max": round(max(latencies), 3) if latencies else None,
            },
            "error_count": len(errors),
            "error_types": dict(sorted({kind: errors.count(kind) for kind in set(errors)}.items())),
            "response_entity_count_total": sum(
                int(item["entity_count"]) for item in outcomes if item["entity_count"] is not None
            ),
        },
        "limitations": [
            "Measured on the current development host, not the production deployment host.",
            "One client and one worker were used; the client serializes JSONL requests with a lock.",
            "This is a bounded synthetic smoke benchmark, not a capacity or multi-replica test.",
            "Request fixture contents and detected values are not written to this report.",
        ],
    }
    write_report(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    report = run_benchmark(
        dataset_path=args.dataset,
        output_path=args.output,
        request_count=args.requests,
        concurrency=args.concurrency,
    )
    print(
        json.dumps(
            {"output": str(args.output), "runtime": report["runtime"]},
            indent=2,
        )
    )
    return 0 if report["runtime"]["error_count"] == 0 and report["runtime"]["fresh_worker_restart_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())