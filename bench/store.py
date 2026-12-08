"""Benchmark result files, the committed result store, and release-over-release comparison."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from bench.spec import SpecError, Suite, load_suite

SCHEMA = 1
PROVENANCES = ("suite", "legacy")
HIGHER = "higher"
LOWER = "lower"
METRICS = {
    "decode_tok_s": HIGHER,
    "prefill_tok_s": HIGHER,
    "sse_wall_tok_s": HIGHER,
    "pure_decode_tok_s": HIGHER,
    "steady_state_tok_s": HIGHER,
    "median_ttft_ms": LOWER,
    "ttft_s": LOWER,
    "step_ms": LOWER,
    "load_s": LOWER,
    "peak_rss_gib": LOWER,
    "context_tokens": HIGHER,
    "compile_pass": HIGHER,
    "compile_total": HIGHER,
    "niah_pass": HIGHER,
    "niah_total": HIGHER,
    "tool_call_pass": HIGHER,
    "tool_call_total": HIGHER,
}
PASS_TOTAL = (("compile_pass", "compile_total"), ("niah_pass", "niah_total"), ("tool_call_pass", "tool_call_total"))
PASS_OF = dict(PASS_TOTAL)
TOTALS = frozenset(PASS_OF.values())
COMMIT_RE = re.compile(r"^[0-9a-f]{4,40}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:-(\d+)-g([0-9a-f]{4,40}))?(-dirty)?$")
DEFAULT_ROOT = Path(__file__).resolve().parent / "results"
DEFAULT_SUITE = Path(__file__).resolve().parent / "suite.toml"


class ResultError(ValueError):
    """Raised when a result file or the result store is invalid."""


@dataclass(frozen=True)
class Run:
    """One measured configuration: mode, workload, method and concurrency."""

    mode: str
    workload: str
    method: str
    concurrency: int
    metrics: dict[str, float | tuple[float, float]]
    shape: dict
    checked: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, str, str, int]:
        """Identity used to match runs across releases."""
        return (self.mode, self.workload, self.method, self.concurrency)


@dataclass(frozen=True)
class Result:
    """A validated result file for one box, build and warpgrid version."""

    box: str
    build: str
    tier: str
    version: str
    commit: str
    provenance: str
    suite_version: int
    corpus_digest: str
    measured_at: str
    runs: tuple[Run, ...]
    source: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Delta:
    """The change of one metric of one run between two releases."""

    key: tuple[str, str, str, int]
    metric: str
    before: float
    after: float
    change: float
    regression: bool


def version_key(version: str) -> tuple[int, int, int, int]:
    """Sort key for ``git describe`` style versions such as ``v0.7.5-12-g141566b``."""
    match = VERSION_RE.match(version)
    if match is None:
        raise ResultError(f"version {version!r} is not vMAJOR.MINOR.PATCH[-N-gHASH]")
    major, minor, patch, since = match.group(1, 2, 3, 4)
    return (int(major), int(minor), int(patch), int(since or 0))


def release_key(version: str) -> tuple[tuple[int, int, int, int], str]:
    """Total order on versions: :func:`version_key`, then the full string to break ties."""
    return (version_key(version), version)


def parse_result(data: dict, suite: Suite) -> Result:
    """Validate a decoded result document against ``suite`` and return it."""
    if not isinstance(data, dict):
        raise ResultError("result must be a JSON object")
    if data.get("schema") != SCHEMA:
        raise ResultError(f"schema must be {SCHEMA}, got {data.get('schema')!r}")
    provenance = data.get("provenance")
    if provenance not in PROVENANCES:
        raise ResultError(f"provenance {provenance!r} is not one of {', '.join(PROVENANCES)}")
    legacy = provenance == "legacy"

    box_id = data.get("box")
    box = suite.boxes.get(box_id) if isinstance(box_id, str) else None
    if box is None:
        raise ResultError(f"unknown box {box_id!r}")
    build_id = data.get("build")
    if build_id not in box.builds:
        raise ResultError(f"box {box_id} does not list build {build_id!r}")
    build = suite.builds[build_id]

    pair = (data.get("suite_version"), data.get("corpus_digest"))
    if pair not in suite.corpus_digests:
        raise ResultError(
            f"suite_version/corpus_digest {pair} is not in the suite history; "
            "the suite history was rewritten or the result is from another suite"
        )

    warpgrid = data.get("warpgrid")
    if not isinstance(warpgrid, dict) or not isinstance(warpgrid.get("version"), str):
        raise ResultError("warpgrid.version is required")
    version = warpgrid["version"]
    version_key(version)
    if not legacy and version.endswith("-dirty"):
        raise ResultError(f"suite results cannot come from a dirty tree ({version})")
    commit = warpgrid.get("commit")
    if not isinstance(commit, str) or not COMMIT_RE.match(commit):
        raise ResultError(f"warpgrid.commit must be a lowercase hex git hash, got {commit!r}")

    source = data.get("source")
    if legacy and (not isinstance(source, str) or not source):
        raise ResultError("legacy results need a source describing where the figures came from")
    notes = data.get("notes", [])
    if not isinstance(notes, list) or not all(isinstance(n, str) for n in notes):
        raise ResultError("notes must be a list of strings")
    measured_at = data.get("measured_at")
    if not isinstance(measured_at, str) or not DATE_RE.match(measured_at):
        raise ResultError(f"measured_at must be a YYYY-MM-DD date, got {measured_at!r}")

    raw_runs = data.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ResultError("runs must be a non-empty list")
    runs = []
    seen = set()
    for index, raw in enumerate(raw_runs):
        run = _parse_run(raw, index, suite, build.modes, legacy, current=pair[0] == suite.version)
        if run.key in seen:
            raise ResultError(f"duplicate run {run.key}")
        seen.add(run.key)
        runs.append(run)

    return Result(
        box=box_id, build=build_id, tier=box.tier, version=version, commit=commit,
        provenance=provenance, suite_version=pair[0], corpus_digest=pair[1], measured_at=measured_at,
        runs=tuple(runs), source=source if legacy else None, notes=tuple(notes),
    )


def _parse_run(raw: dict, index: int, suite: Suite, modes: tuple[str, ...], legacy: bool, *, current: bool) -> Run:
    where = f"runs[{index}]"
    if not isinstance(raw, dict):
        raise ResultError(f"{where} must be an object")
    mode, workload, method = (raw.get(k) for k in ("mode", "workload", "method"))
    for name, value in (("mode", mode), ("workload", workload), ("method", method)):
        if not isinstance(value, str) or not value:
            raise ResultError(f"{where}.{name} must be a non-empty string")
    if not legacy and current:
        if workload not in suite.workloads:
            raise ResultError(f"{where}: workload {workload!r} is not in the suite")
        if mode not in modes:
            raise ResultError(f"{where}: mode {mode!r} is not a mode of this build")
    concurrency = raw.get("concurrency")
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or concurrency < 1:
        raise ResultError(f"{where}.concurrency must be a positive integer")
    shape = raw.get("shape", {})
    if not isinstance(shape, dict):
        raise ResultError(f"{where}.shape must be an object")
    metrics_raw = raw.get("metrics")
    if not isinstance(metrics_raw, dict) or not metrics_raw:
        raise ResultError(f"{where}.metrics must be a non-empty object")
    metrics: dict[str, float | tuple[float, float]] = {}
    for name, value in metrics_raw.items():
        if name not in METRICS:
            raise ResultError(f"{where}: unknown metric {name!r}")
        metrics[name] = _metric_value(value, f"{where}.{name}", legacy)
    for passed, total in PASS_TOTAL:
        if (passed in metrics) != (total in metrics):
            raise ResultError(f"{where}: {passed} and {total} must be given together")
        if passed in metrics:
            pass_low, pass_high = _bounds(metrics[passed])
            total_low, total_high = _bounds(metrics[total])
            if pass_low > total_low or pass_high > total_high:
                raise ResultError(f"{where}: {passed} exceeds {total}")
    checked = _checked(raw, where, suite, workload, metrics, legacy, current)
    return Run(mode=mode, workload=workload, method=method, concurrency=concurrency, metrics=metrics, shape=shape,
               checked=checked)


def _checked(raw: dict, where: str, suite: Suite, workload: str, metrics: dict, legacy: bool,
             current: bool) -> tuple[str, ...]:
    value = raw.get("checked")
    if value is None:
        if not legacy and "compile_pass" in metrics:
            raise ResultError(f"{where}: a suite compile score needs checked, the prompt ids it compiled")
        return ()
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ResultError(f"{where}.checked must be a list of prompt ids")
    if len(set(value)) != len(value):
        raise ResultError(f"{where}.checked lists a prompt twice")
    if not legacy and current:
        allowed = set(suite.workloads[workload].prompts)
        foreign = [v for v in value if v not in allowed]
        if foreign:
            raise ResultError(f"{where}.checked names prompts outside workload {workload}: {', '.join(foreign)}")
    if not legacy:
        if "compile_total" in metrics and len(value) != metrics["compile_total"]:
            raise ResultError(f"{where}.checked lists {len(value)} prompts but compile_total is "
                              f"{metrics['compile_total']}")
    return tuple(value)


def _bounds(value: float | tuple[float, float]) -> tuple[float, float]:
    return value if isinstance(value, tuple) else (value, value)


def _metric_value(value, where: str, legacy: bool) -> float | tuple[float, float]:
    if isinstance(value, list):
        if not legacy:
            raise ResultError(f"{where}: ranges are only allowed in legacy results")
        if len(value) != 2:
            raise ResultError(f"{where}: a range is [low, high]")
        low, high = (_number(v, where) for v in value)
        if low > high:
            raise ResultError(f"{where}: range low {low} exceeds high {high}")
        return (low, high)
    return _number(value, where)


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ResultError(f"{where} must be a finite non-negative number, got {value!r}")
    return value


def result_path(root: Path, suite: Suite, box_id: str, build_id: str, version: str) -> Path:
    """Return where the result for ``box_id``/``build_id`` at ``version`` is stored."""
    box = suite.boxes.get(box_id)
    if box is None:
        raise ResultError(f"unknown box {box_id!r}")
    return Path(root) / box.tier / box_id / build_id / f"{version}.json"


def canonical_json(data: dict) -> str:
    """Serialise a result deterministically: sorted keys, two-space indent, final newline."""
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def write_result(root: Path, suite: Suite, data: dict) -> Path:
    """Validate ``data`` and write it to its canonical place under ``root``."""
    result = parse_result(data, suite)
    path = result_path(root, suite, result.box, result.build, result.version)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(data), encoding="utf-8")
    return path


def load_result(path: Path, suite: Suite, *, root: Path) -> Result:
    """Load one result file and check it sits at its canonical path under ``root``."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = parse_result(data, suite)
    except (OSError, json.JSONDecodeError, ResultError) as exc:
        raise ResultError(f"{path}: {exc}") from exc
    expected = result_path(root, suite, result.box, result.build, result.version)
    if expected.resolve() != path.resolve():
        raise ResultError(f"{path}: belongs at {expected}")
    return result


def load_store(root: Path, suite: Suite) -> list[Result]:
    """Load every result under ``root``, ordered by tier, box, build and version."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sort_results(suite, [load_result(path, suite, root=root) for path in sorted(root.rglob("*.json"))])


def sort_results(suite: Suite, results: list[Result]) -> list[Result]:
    """Order results by tier, box (suite order), build, version and provenance."""
    tier_order = {tier.id: i for i, tier in enumerate(suite.tiers)}
    box_order = {box_id: i for i, box_id in enumerate(suite.boxes)}
    return sorted(
        results,
        key=lambda r: (tier_order[r.tier], box_order[r.box], r.build, release_key(r.version), r.provenance),
    )


def previous_release(results: list[Result], box_id: str, build_id: str, version: str, *,
                     provenance: str | None = None) -> Result | None:
    """Return the newest result older than ``version`` for the same box and build (and provenance, if given)."""
    current = version_key(version)
    older = [r for r in results if r.box == box_id and r.build == build_id and version_key(r.version) < current
             and (provenance is None or r.provenance == provenance)]
    return max(older, key=lambda r: release_key(r.version), default=None)


def incomparable_reason(previous: Result, current: Result) -> str | None:
    """Return why two results cannot be compared, or ``None`` when they can."""
    if (previous.box, previous.build) != (current.box, current.build):
        return f"different box/build ({previous.box}/{previous.build} vs {current.box}/{current.build})"
    if previous.provenance != current.provenance:
        return f"different provenance ({previous.provenance} vs {current.provenance})"
    if (previous.suite_version, previous.corpus_digest) != (current.suite_version, current.corpus_digest):
        return f"different suite versions (v{previous.suite_version} vs v{current.suite_version})"
    return None


def compare(previous: Result, current: Result, *, noise: float) -> list[Delta]:
    """Compare matching runs and metrics; flag changes worse than ``noise`` as regressions.

    Runs match on mode, workload, method and concurrency, and must also share the same
    request shape. A pass count (such as ``compile_pass``) is compared only when both runs
    checked the same items, and the totals themselves are never compared. Raises :class:`ResultError` for an invalid ``noise`` or for results
    that measured different things (see :func:`incomparable_reason`).
    """
    if not isinstance(noise, (int, float)) or not math.isfinite(noise) or noise < 0:
        raise ResultError(f"noise must be a finite non-negative fraction, got {noise!r}")
    reason = incomparable_reason(previous, current)
    if reason is not None:
        raise ResultError(f"not comparable: {reason}")
    before_runs = {run.key: run for run in previous.runs}
    deltas = []
    for run in current.runs:
        old = before_runs.get(run.key)
        if old is None or old.shape != run.shape:
            continue
        for metric, after in run.metrics.items():
            if metric in TOTALS:
                continue
            if metric in PASS_OF and (old.metrics.get(PASS_OF[metric]) != run.metrics.get(PASS_OF[metric])
                                      or old.checked != run.checked):
                continue
            before = old.metrics.get(metric)
            if before is None or isinstance(before, tuple) or isinstance(after, tuple) or before == 0:
                continue
            change = (after - before) / before
            worse = -change if METRICS[metric] == HIGHER else change
            deltas.append(Delta(run.key, metric, before, after, change, worse > noise))
    return deltas


def _noise_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"noise must be a finite non-negative fraction, got {text!r}")
    return value


def main(argv: list[str] | None = None) -> int:
    """Command line: ``validate`` the store or ``compare`` a result with the previous release."""
    parser = argparse.ArgumentParser(prog="python3 -m bench.store")
    parser.add_argument("--suite", default=str(DEFAULT_SUITE))
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    cmp_parser = sub.add_parser("compare")
    cmp_parser.add_argument("--box", required=True)
    cmp_parser.add_argument("--build", required=True)
    cmp_parser.add_argument("--version", required=True)
    cmp_parser.add_argument("--noise", type=_noise_arg, default=0.05)
    args = parser.parse_args(argv)

    try:
        suite = load_suite(args.suite)
        results = load_store(Path(args.root), suite)
    except (SpecError, ResultError) as exc:
        print(f"invalid: {exc}")
        return 1

    if args.command == "validate":
        print(f"ok: {len(results)} result file(s) valid")
        return 0

    current = next(
        (r for r in results if (r.box, r.build, r.version) == (args.box, args.build, args.version)), None
    )
    if current is None:
        print(f"no result for {args.box} / {args.build} / {args.version}")
        return 1
    previous = previous_release(results, args.box, args.build, args.version, provenance=current.provenance)
    if previous is None:
        print(f"no previous release for {args.box} / {args.build} before {args.version}")
        return 0
    reason = incomparable_reason(previous, current)
    if reason is not None:
        print(f"not comparable with {previous.version}: {reason}")
        return 0
    deltas = compare(previous, current, noise=args.noise)
    print(f"{args.box} / {args.build}: {previous.version} -> {current.version} (noise {args.noise:.0%})")
    for d in deltas:
        flag = "REGRESSION" if d.regression else "ok"
        mode, workload, method, conc = d.key
        print(f"  {mode:<12} {workload:<8} {method:<6} c={conc:<3} {d.metric:<20} "
              f"{d.before:>10.2f} -> {d.after:>10.2f} {d.change:+7.1%}  {flag}")
    return 1 if any(d.regression for d in deltas) else 0


if __name__ == "__main__":
    sys.exit(main())
