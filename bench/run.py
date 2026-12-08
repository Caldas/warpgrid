"""Run the standard prose + code benchmark suite on one box and write its result file."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from bench.spec import Compiler, SpecError, Suite, corpus_digest, load_suite, server_capacity, verify_corpus
from bench.store import DEFAULT_ROOT, DEFAULT_SUITE, ResultError, result_path, version_key, write_result

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.S)
WARMUP_TOKENS = 8
NO_DRAFTER = "/nonexistent/wgbench-no-drafter"


class RunError(RuntimeError):
    """Raised when a benchmark run cannot be carried out or its inputs are unusable."""


@dataclass(frozen=True)
class Stream:
    """Timing and token counts of one streamed chat completion."""

    ttft_s: float
    wall_s: float
    prompt_tokens: int
    completion_tokens: int
    text: str


def stream_chat(base_url: str, payload: dict, *, timeout: float) -> Stream:
    """POST one streaming chat completion and measure it, within a total deadline of ``timeout`` seconds.

    Every socket operation is bounded by the time left, so neither a stalled server nor one trickling bytes can
    stretch a request past its deadline. The response must be close-delimited, as warpgrid's server sends it.
    """
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme != "http" or not parts.hostname:
        raise RunError(f"base URL {base_url!r} is not an http:// URL")
    host, port = parts.hostname, parts.port or 80
    path = parts.path.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(payload).encode()
    start = time.perf_counter()

    def remaining() -> float:
        left = timeout - (time.perf_counter() - start)
        if left <= 0:
            raise RunError(f"request to {base_url} exceeded its {timeout:g} s deadline")
        return left

    ttft = None
    text: list[str] = []
    usage: dict = {}
    done = False
    try:
        with socket.create_connection((host, port), timeout=remaining()) as sock:
            request = (f"POST {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
                       f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body
            sock.settimeout(remaining())
            sock.sendall(request)

            def receive() -> bytes:
                sock.settimeout(remaining())
                chunk = sock.recv(65536)
                remaining()
                return chunk

            pending = b""
            while b"\r\n\r\n" not in pending:
                chunk = receive()
                if not chunk:
                    raise RunError(f"{base_url} closed the connection before sending response headers")
                pending += chunk
                if len(pending) > 65536:
                    raise RunError(f"{base_url} sent oversized response headers")
            head, pending = pending.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            status = lines[0].split(" ")
            if len(status) < 2 or status[1] != "200":
                raise RunError(f"request to {base_url} returned {lines[0]!r}")
            headers = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:])}
            if "chunked" in headers.get("transfer-encoding", "").lower():
                raise RunError(f"{base_url} sent a chunked response; warpgrid streams are close-delimited")

            while not done:
                while not done and b"\n" in pending:
                    raw, pending = pending.split(b"\n", 1)
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if event.get("error"):
                        raise RunError(f"server reported an error: {event['error']}")
                    if event.get("usage"):
                        usage = event["usage"]
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        piece = delta.get("content") or ""
                        if ttft is None and (piece or delta.get("reasoning") or delta.get("reasoning_content")):
                            ttft = time.perf_counter() - start
                        text.append(piece)
                if done:
                    break
                chunk = receive()
                if not chunk:
                    break
                pending += chunk
    except (OSError, json.JSONDecodeError) as exc:
        remaining()
        raise RunError(f"request to {base_url} failed: {exc}") from exc
    if not done:
        raise RunError(f"stream from {base_url} ended without [DONE]")
    if not isinstance(usage.get("completion_tokens"), int) or not isinstance(usage.get("prompt_tokens"), int):
        raise RunError(f"stream from {base_url} carried no token usage")
    if ttft is None:
        raise RunError(f"stream from {base_url} produced no tokens")
    return Stream(
        ttft_s=ttft,
        wall_s=time.perf_counter() - start,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        text="".join(text),
    )


def aggregate(streams: list[Stream], *, wall_s: float) -> dict[str, float]:
    """Compute SSE wall, pure decode and median TTFT (plus prefill at ``c=1``) for one step."""
    total = sum(s.completion_tokens for s in streams)
    median_ttft = statistics.median(s.ttft_s for s in streams)
    metrics = {
        "sse_wall_tok_s": total / wall_s,
        "pure_decode_tok_s": total / max(wall_s - median_ttft, 1e-9),
        "median_ttft_ms": median_ttft * 1000.0,
    }
    if len(streams) == 1 and streams[0].prompt_tokens > 0:
        metrics["prefill_tok_s"] = streams[0].prompt_tokens / max(streams[0].ttft_s, 1e-9)
    return metrics


def median_metrics(samples: list[dict[str, float]]) -> dict[str, float]:
    """Return the per-metric median over several samples."""
    return {name: statistics.median(s[name] for s in samples) for name in samples[0]}


def _payload(model: str, prompt: str, salt: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": f"Benchmark request {salt}."},
            {"role": "user", "content": prompt},
        ],
    }


def measure_step(base_url: str, model: str, prompts: list[str], *, concurrency: int, max_tokens: int,
                 sample: int, salt: str, timeout: float) -> dict[str, float]:
    """Send ``concurrency`` simultaneous requests (one sample of one ladder step) and aggregate them."""
    barrier = threading.Barrier(concurrency)

    def one(i: int) -> Stream:
        prompt = prompts[(sample * concurrency + i) % len(prompts)]
        payload = _payload(model, prompt, f"{salt}-c{concurrency}-s{sample}-r{i}", max_tokens)
        barrier.wait(timeout=timeout)
        return stream_chat(base_url, payload, timeout=timeout)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        streams = list(pool.map(one, range(concurrency)))
    return aggregate(streams, wall_s=time.perf_counter() - start)


def extract_code(text: str) -> str:
    """Return the first fenced code block of a reply, or the whole reply when it has none."""
    match = CODE_BLOCK_RE.search(text)
    code = match.group(1) if match else text
    return code if code.endswith("\n") else code + "\n"


def compile_check(compiler: Compiler, source: str, *, timeout: float) -> bool | None:
    """Compile ``source`` with ``compiler``; ``None`` when the compiler is not installed."""
    with tempfile.TemporaryDirectory(prefix="wgbench-") as tmp:
        src = Path(tmp) / f"main{compiler.suffix}"
        src.write_text(source, encoding="utf-8")
        cmd = [part.replace("{src}", str(src)).replace("{tmp}", tmp) for part in compiler.cmd]
        try:
            done = subprocess.run(cmd, cwd=tmp, capture_output=True, timeout=timeout)
        except FileNotFoundError:
            return None
        except subprocess.TimeoutExpired:
            return False
        return done.returncode == 0


def recipe_env(mode: str, *, port: int, max_slots: int, max_seq_len: int, base_env: dict) -> dict:
    """Environment that makes a ``recipes/*.sh`` launcher start ``mode`` with the suite's limits.

    The ``dflash2`` mode needs ``DFLASH2_DIR`` in ``base_env`` pointing at the drafter checkpoint;
    every other mode points ``DFLASH2_DIR`` at a path that cannot exist, because the recipes
    substitute their default drafter for an empty value.
    """
    env = dict(base_env)
    env.update(PORT=str(port), MAX_SLOTS=str(max_slots), MAX_SEQ_LEN=str(max_seq_len))
    if mode == "dflash2":
        drafter = base_env.get("DFLASH2_DIR", "")
        if not drafter or not os.path.isdir(drafter):
            raise RunError("the dflash2 mode needs DFLASH2_DIR set to the drafter checkpoint directory")
        env["MODE"] = "lossless"
    else:
        env["MODE"] = mode
        env["DFLASH2_DIR"] = NO_DRAFTER
    return env


def git_version(run_git) -> tuple[str, str]:
    """Return ``(version, commit)`` for a clean, tagged tree; ``run_git(args)`` returns git's output."""
    version = run_git(["describe", "--tags", "--always", "--dirty"]).strip()
    commit = run_git(["rev-parse", "--short=7", "HEAD"]).strip()
    if version.endswith("-dirty"):
        raise RunError(f"working tree is dirty ({version}); commit or stash before benchmarking")
    try:
        version_key(version)
    except ResultError as exc:
        raise RunError(f"cannot benchmark an untagged tree: {exc}") from exc
    return version, commit


def _model_id(base_url: str, timeout: float) -> str:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/v1/models", timeout=timeout) as response:
            return json.loads(response.read())["data"][0]["id"]
    except (urllib.error.URLError, OSError, KeyError, IndexError, json.JSONDecodeError) as exc:
        raise RunError(f"cannot list models at {base_url}: {exc}") from exc


def plan(suite: Suite, box_id: str, build_id: str) -> tuple[int, list[tuple[str, tuple[int, ...]]]]:
    """Return the server's sequence length and ``(workload, ladder)`` for every workload of the tier.

    One server serves every workload, so it is sized for the longest workload, and every
    ladder is capped by the slots that fit at that length (see :func:`bench.spec.server_capacity`).
    """
    box = suite.boxes[box_id]
    tier = next(t for t in suite.tiers if t.id == box.tier)
    server_len, server = server_capacity(suite, box_id, build_id)
    if not server.fits:
        raise RunError(f"{build_id} does not fit on {box_id} at {server_len} tokens")
    return server_len, [(w, server.ladder) for w in tier.workloads]


def step_samples(prompt_count: int, concurrency: int, samples: int) -> int:
    """Return how many samples one ladder step takes: at least ``samples``, and enough to send every prompt."""
    return max(samples, math.ceil(prompt_count / concurrency))


def check_server_version(base_url: str, expected: str, *, timeout: float) -> None:
    """Refuse to measure unless the server's ``/health`` version is the version the result will record."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health", timeout=timeout) as response:
            version = json.loads(response.read()).get("version")
    except (urllib.error.URLError, OSError, json.JSONDecodeError, AttributeError) as exc:
        raise RunError(f"cannot read the server version from {base_url}/health: {exc}") from exc
    if not isinstance(version, str) or not version:
        raise RunError(f"the server at {base_url} does not report its version on /health")
    if version != expected:
        raise RunError(f"the server at {base_url} is warpgrid {version}, but this run records {expected}; "
                       "rebuild warpgrid from this checkout or pass the matching --version")


def run_mode(suite: Suite, box_id: str, build_id: str, mode: str, base_url: str, *, samples: int,
             timeout: float, compile_timeout: float) -> tuple[list[dict], list[str]]:
    """Run every workload of the box's tier in one mode against a running server."""
    if box_id not in suite.boxes or build_id not in suite.boxes[box_id].builds:
        raise RunError(f"box {box_id!r} does not list build {build_id!r}")
    if mode not in suite.box_modes(box_id, build_id):
        raise RunError(f"mode {mode!r} is not a mode {box_id} runs for {build_id}")
    problems = verify_corpus(suite)
    if problems:
        raise RunError("the prompt corpus does not match the suite manifest: " + "; ".join(problems))
    _, steps = plan(suite, box_id, build_id)
    model = _model_id(base_url, timeout)
    salt = os.urandom(6).hex()
    runs: list[dict] = []
    notes: list[str] = []
    for workload_id, ladder in steps:
        workload = suite.workloads[workload_id]
        prompts = [suite.corpus[p].text() for p in workload.prompts]
        stream_chat(base_url, _payload(model, prompts[0], f"{salt}-warmup-{workload_id}", WARMUP_TOKENS),
                    timeout=timeout)
        for concurrency in ladder:
            count = step_samples(len(prompts), concurrency, samples)
            per_sample = [
                measure_step(base_url, model, prompts, concurrency=concurrency, max_tokens=workload.max_tokens,
                             sample=s, salt=f"{salt}-{workload_id}", timeout=timeout)
                for s in range(count)
            ]
            runs.append({"mode": mode, "workload": workload_id, "method": "sse", "concurrency": concurrency,
                         "shape": {"samples": count, "requests": count * concurrency, "prompts": len(prompts)},
                         "metrics": median_metrics(per_sample)})
        if workload.kind == "code":
            passed, checked, skipped = _compile_pass(suite, workload.prompts, model, base_url, salt,
                                                   workload.max_tokens, timeout, compile_timeout)
            notes += [f"compile check skipped for {lang}: compiler not installed" for lang in skipped]
            first = next(r for r in runs if r["workload"] == workload_id and r["concurrency"] == ladder[0])
            if checked:
                first["metrics"].update(compile_pass=passed, compile_total=len(checked))
                first["checked"] = checked
    return runs, notes


def _compile_pass(suite: Suite, prompt_ids, model, base_url, salt, max_tokens, timeout, compile_timeout):
    passed = 0
    checked: list[str] = []
    skipped: list[str] = []
    for prompt_id in prompt_ids:
        item = suite.corpus[prompt_id]
        reply = stream_chat(base_url, _payload(model, item.text(), f"{salt}-compile-{prompt_id}", max_tokens),
                            timeout=timeout)
        ok = compile_check(suite.compilers[item.lang], extract_code(reply.text), timeout=compile_timeout)
        if ok is None:
            if item.lang not in skipped:
                skipped.append(item.lang)
            continue
        checked.append(prompt_id)
        passed += int(ok)
    return passed, checked, skipped


def build_result(suite: Suite, box_id: str, build_id: str, version: str, commit: str, measured_at: str,
                 runs: list[dict], notes: list[str]) -> dict:
    """Assemble a suite-provenance result document."""
    data = {
        "schema": 1,
        "suite_version": suite.version,
        "corpus_digest": corpus_digest(suite),
        "provenance": "suite",
        "box": box_id,
        "build": build_id,
        "warpgrid": {"version": version, "commit": commit},
        "measured_at": measured_at,
        "runs": runs,
    }
    if notes:
        data["notes"] = list(notes)
    return data


def merge_result(existing: dict | None, new: dict) -> dict:
    """Merge a new run into the stored result for the same version, replacing matching runs."""
    if existing is None:
        return new
    for field in ("warpgrid", "suite_version", "corpus_digest", "provenance", "box", "build"):
        if existing.get(field) != new.get(field):
            raise RunError(
                f"stored result has {field}={existing.get(field)!r}, this run has {new.get(field)!r}; "
                "move the stored file aside to record a new measurement"
            )

    def key(run: dict) -> tuple:
        return (run["mode"], run["workload"], run["method"], run["concurrency"])

    fresh = {key(r): r for r in new["runs"]}
    runs = [fresh.pop(key(r), r) for r in existing["runs"]] + list(fresh.values())
    merged = dict(new, runs=runs)
    notes = list(dict.fromkeys(new.get("notes", []) + existing.get("notes", [])))
    if notes:
        merged["notes"] = notes
    return merged


def _git(args: list[str]) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


def _wait_ready(base_url: str, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RunError(f"warpgrid exited with code {process.returncode} before it was ready")
        try:
            _model_id(base_url, timeout=5)
            return
        except RunError:
            time.sleep(2)
    raise RunError(f"warpgrid was not ready after {timeout:.0f} s")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _launch_and_run(suite: Suite, args, mode: str, version: str) -> tuple[list[dict], list[str]]:
    box = suite.boxes[args.box]
    recipe = box.recipes.get(args.build)
    if recipe is None:
        raise RunError(f"box {args.box} has no recipe for {args.build}; start warpgrid yourself and use --attach")
    max_seq_len, steps = plan(suite, args.box, args.build)
    max_slots = max(max(ladder) for _, ladder in steps)
    env = recipe_env(mode, port=args.port, max_slots=max_slots, max_seq_len=max_seq_len, base_env=dict(os.environ))
    log_path = Path(tempfile.gettempdir()) / f"wgbench-{args.box}-{args.build}-{mode}.log"
    print(f"starting {recipe} (MODE={env['MODE']}), log: {log_path}")
    with open(log_path, "wb") as log:
        process = subprocess.Popen(["bash", str(REPO_ROOT / recipe)], cwd=REPO_ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            base_url = f"http://127.0.0.1:{args.port}"
            _wait_ready(base_url, process, args.startup_timeout)
            check_server_version(base_url, version, timeout=args.timeout)
            return run_mode(suite, args.box, args.build, mode, base_url, samples=args.samples,
                            timeout=args.timeout, compile_timeout=args.compile_timeout)
        finally:
            _stop(process)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; see ``python3 -m bench.run --help``."""
    parser = argparse.ArgumentParser(prog="python3 -m bench.run")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE))
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--box", required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument("--mode", action="append", help="repeatable; default: every mode the box runs for the build")
    parser.add_argument("--attach", help="URL of an already running warpgrid (one mode only)")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600.0, help="per-request timeout in seconds")
    parser.add_argument("--compile-timeout", type=float, default=120.0)
    parser.add_argument("--startup-timeout", type=float, default=1800.0)
    parser.add_argument("--port", type=int, default=18888)
    parser.add_argument("--version", help="override git describe (needs --commit)")
    parser.add_argument("--commit")
    parser.add_argument("--measured-at", default=datetime.date.today().isoformat())
    args = parser.parse_args(argv)

    try:
        suite = load_suite(args.suite)
        if args.box not in suite.boxes or args.build not in suite.boxes[args.box].builds:
            raise RunError(f"box {args.box!r} does not list build {args.build!r}")
        modes = args.mode or list(suite.box_modes(args.box, args.build))
        if args.attach and len(modes) != 1:
            print("--attach measures the one mode the running server was started with: pass exactly one --mode")
            return 2
        if args.samples < 1:
            raise RunError("--samples must be at least 1")
        if (args.version is None) != (args.commit is None):
            raise RunError("--version and --commit go together")
        version, commit = (args.version, args.commit) if args.version else git_version(_git)
        runs: list[dict] = []
        notes: list[str] = []
        for mode in modes:
            if args.attach:
                check_server_version(args.attach, version, timeout=args.timeout)
                mode_runs, mode_notes = run_mode(suite, args.box, args.build, mode, args.attach,
                                                 samples=args.samples, timeout=args.timeout,
                                                 compile_timeout=args.compile_timeout)
            else:
                mode_runs, mode_notes = _launch_and_run(suite, args, mode, version)
            runs += mode_runs
            notes += [n for n in mode_notes if n not in notes]
        new = build_result(suite, args.box, args.build, version, commit, args.measured_at, runs, notes)
        root = Path(args.root)
        path = result_path(root, suite, args.box, args.build, version)
        existing = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        written = write_result(root, suite, merge_result(existing, new))
    except (RunError, SpecError, ResultError, OSError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"wrote {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
