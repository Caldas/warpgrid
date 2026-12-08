"""Load and validate the benchmark suite specification (``bench/suite.toml``)."""

from __future__ import annotations

import hashlib
import json
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1024**3
BOX_STATUSES = ("measured", "untested", "planned")
WORKLOAD_KINDS = ("prose", "code")
SOURCE_PLACEHOLDER = "{src}"


class SpecError(ValueError):
    """Raised when the suite specification is malformed or inconsistent."""


@dataclass(frozen=True)
class Tier:
    """A hardware class: groups boxes in reports and selects their workloads."""

    id: str
    title: str
    workloads: tuple[str, ...]


@dataclass(frozen=True)
class Build:
    """One quantised build of a model, with the memory it needs."""

    id: str
    model: str
    quant: str
    weights_gib: float
    resident_gib: float
    kv_bytes_per_token: int
    state_bytes_per_slot: int
    modes: tuple[str, ...]


@dataclass(frozen=True)
class Box:
    """One machine configuration (chip, memory size and node count)."""

    id: str
    tier: str
    title: str
    chip: str
    backend: str
    memory_gib: float
    usable_gib: float
    nodes: int
    status: str
    builds: tuple[str, ...]
    bandwidth_gbs: float | None = None
    recipes: dict[str, str] = field(default_factory=dict)
    modes: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class CorpusItem:
    """A frozen prompt file pinned by its SHA-256."""

    id: str
    kind: str
    path: str
    sha256: str
    abspath: Path
    lang: str | None = None

    def text(self) -> str:
        """Return the prompt text."""
        return self.abspath.read_text(encoding="utf-8")


@dataclass(frozen=True)
class Workload:
    """A fixed set of prompts run with fixed request shapes."""

    id: str
    kind: str
    prompts: tuple[str, ...]
    max_tokens: int
    max_seq_len: int


@dataclass(frozen=True)
class Compiler:
    """The command used to check that generated code in one language compiles."""

    lang: str
    cmd: tuple[str, ...]
    suffix: str


@dataclass(frozen=True)
class Capacity:
    """How many concurrent requests of a given length fit on a box."""

    fits: bool
    max_slots: int
    ladder: tuple[int, ...]


@dataclass(frozen=True)
class Suite:
    """The whole validated benchmark specification."""

    version: int
    ladder: tuple[int, ...]
    corpus_digests: tuple[tuple[int, str], ...]
    tiers: tuple[Tier, ...]
    builds: dict[str, Build]
    boxes: dict[str, Box]
    corpus: dict[str, CorpusItem]
    workloads: dict[str, Workload]
    compilers: dict[str, Compiler]

    def box_modes(self, box_id: str, build_id: str) -> tuple[str, ...]:
        """Modes ``box_id`` runs for ``build_id``: its declared subset, else every build mode."""
        return self.boxes[box_id].modes.get(build_id, self.builds[build_id].modes)

    def boxes_by_tier(self) -> dict[str, list[Box]]:
        """Group boxes by tier, in tier order and then file order."""
        grouped: dict[str, list[Box]] = {t.id: [] for t in self.tiers}
        for box in self.boxes.values():
            grouped[box.tier].append(box)
        return grouped


def corpus_digest(suite: Suite) -> str:
    """Return the suite digest: every prompt's kind, language and file hash, every workload, compile check and the ladder.

    Any change to what a run measures changes the digest, so it needs a new suite version.
    """
    records = [f"{item.id}:{item.kind}:{item.lang or '-'}:{item.sha256}" for item in suite.corpus.values()]
    records += [
        f"workload:{w.id}:{w.kind}:{','.join(w.prompts)}:{w.max_tokens}:{w.max_seq_len}"
        for w in suite.workloads.values()
    ]
    records += [f"compiler:{c.lang}:{json.dumps(list(c.cmd))}:{c.suffix}" for c in suite.compilers.values()]
    records.append("ladder:" + ",".join(str(c) for c in suite.ladder))
    return _digest_of(records)


def verify_corpus(suite: Suite) -> list[str]:
    """Return one message per corpus file that is missing or whose hash differs."""
    problems = []
    for item in suite.corpus.values():
        if not item.abspath.is_file():
            problems.append(f"corpus {item.id}: missing file {item.path}")
            continue
        actual = hashlib.sha256(item.abspath.read_bytes()).hexdigest()
        if actual != item.sha256:
            problems.append(f"corpus {item.id}: sha256 {actual} != manifest {item.sha256}")
    return problems


def server_capacity(suite: Suite, box_id: str, build_id: str) -> tuple[int, Capacity]:
    """Return the sequence length one server needs for every workload of the box's tier, and its capacity.

    The runner starts one server per mode for all of the tier's workloads, so the server is sized
    for the longest workload and every workload's ladder is capped by the slots that fit at that length.
    """
    box = suite.boxes.get(box_id)
    if box is None:
        raise SpecError(f"unknown box {box_id!r}")
    tier = next(t for t in suite.tiers if t.id == box.tier)
    server_len = max(suite.workloads[w].max_seq_len for w in tier.workloads)
    return server_len, capacity(suite, box_id, build_id, max_seq_len=server_len)


def capacity(suite: Suite, box_id: str, build_id: str, *, max_seq_len: int) -> Capacity:
    """Compute how many ``max_seq_len`` requests of ``build_id`` fit on ``box_id``."""
    box = suite.boxes.get(box_id)
    if box is None:
        raise SpecError(f"unknown box {box_id!r}")
    if build_id not in box.builds:
        raise SpecError(f"box {box_id!r} does not list build {build_id!r}")
    if max_seq_len <= 0:
        raise SpecError(f"max_seq_len must be positive, got {max_seq_len}")
    build = suite.builds[build_id]
    budget = (box.usable_gib - build.resident_gib) * GIB
    per_slot = build.kv_bytes_per_token * max_seq_len + build.state_bytes_per_slot
    if budget <= 0:
        slots = 0
    elif per_slot <= 0:
        slots = suite.ladder[-1]
    else:
        slots = int(budget // per_slot)
    ladder = tuple(c for c in suite.ladder if c <= slots)
    return Capacity(fits=slots >= 1, max_slots=slots, ladder=ladder)


def load_suite(path: str | Path) -> Suite:
    """Parse and validate a suite file; raise :class:`SpecError` on any problem."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SpecError(f"{path}: {exc}") from exc
    base = path.parent

    head = _section(raw, "suite", dict)
    version = _int(head, "version", "suite")
    ladder = tuple(_list(head, "ladder", "suite"))
    if not ladder or any(not isinstance(c, int) or c <= 0 for c in ladder) or list(ladder) != sorted(set(ladder)):
        raise SpecError(f"suite ladder must be strictly increasing positive integers, got {list(ladder)}")
    history = tuple(
        (_int(h, "version", "suite.history"), _str(h, "corpus_digest", "suite.history"))
        for h in _list(head, "history", "suite")
    )

    compilers = {}
    for lang, entry in _section(raw, "compiler", dict).items():
        cmd = tuple(_list(entry, "cmd", f"compiler.{lang}"))
        if not cmd or SOURCE_PLACEHOLDER not in cmd:
            raise SpecError(f"compiler.{lang} cmd must contain {SOURCE_PLACEHOLDER}")
        compilers[lang] = Compiler(lang=lang, cmd=cmd, suffix=_str(entry, "suffix", f"compiler.{lang}"))

    corpus = {}
    for entry in _section(raw, "corpus", list):
        cid = _str(entry, "id", "corpus")
        kind = _kind(entry, f"corpus {cid}")
        lang = entry.get("lang")
        if kind == "code" and lang not in compilers:
            raise SpecError(f"corpus {cid}: language {lang!r} has no [compiler.{lang}] entry")
        rel = _str(entry, "path", f"corpus {cid}")
        _unique(corpus, cid, "corpus")
        corpus[cid] = CorpusItem(
            id=cid, kind=kind, path=rel, sha256=_str(entry, "sha256", f"corpus {cid}"),
            abspath=base / rel, lang=lang if kind == "code" else None,
        )

    workloads = {}
    for entry in _section(raw, "workload", list):
        wid = _str(entry, "id", "workload")
        kind = _kind(entry, f"workload {wid}")
        prompts = tuple(_list(entry, "prompts", f"workload {wid}"))
        for pid in prompts:
            item = corpus.get(pid)
            if item is None:
                raise SpecError(f"workload {wid}: unknown prompt {pid!r}")
            if item.kind != kind:
                raise SpecError(f"workload {wid} is {kind} but prompt {pid!r} is {item.kind}")
        _unique(workloads, wid, "workload")
        workloads[wid] = Workload(
            id=wid, kind=kind, prompts=prompts,
            max_tokens=_positive(entry, "max_tokens", f"workload {wid}"),
            max_seq_len=_positive(entry, "max_seq_len", f"workload {wid}"),
        )

    tiers: dict[str, Tier] = {}
    for entry in _section(raw, "tier", list):
        tid = _str(entry, "id", "tier")
        names = tuple(_list(entry, "workloads", f"tier {tid}"))
        for name in names:
            if name not in workloads:
                raise SpecError(f"tier {tid}: unknown workload {name!r}")
        _unique(tiers, tid, "tier")
        tiers[tid] = Tier(id=tid, title=_str(entry, "title", f"tier {tid}"), workloads=names)

    builds = {}
    for entry in _section(raw, "build", list):
        bid = _str(entry, "id", "build")
        where = f"build {bid}"
        weights = _num(entry, "weights_gib", where)
        resident = _num(entry, "resident_gib", where) if "resident_gib" in entry else weights
        kv = _int(entry, "kv_bytes_per_token", where)
        state = _int(entry, "state_bytes_per_slot", where) if "state_bytes_per_slot" in entry else 0
        if weights <= 0 or not 0 < resident <= weights or kv < 0 or state < 0:
            raise SpecError(
                f"{where}: needs weights_gib > 0, 0 < resident_gib <= weights_gib, "
                "and non-negative kv_bytes_per_token and state_bytes_per_slot"
            )
        _unique(builds, bid, "build")
        builds[bid] = Build(
            id=bid, model=_str(entry, "model", where), quant=_str(entry, "quant", where),
            weights_gib=weights, resident_gib=resident, kv_bytes_per_token=kv,
            state_bytes_per_slot=state, modes=tuple(_list(entry, "modes", where)),
        )

    boxes = {}
    for entry in _section(raw, "box", list):
        xid = _str(entry, "id", "box")
        where = f"box {xid}"
        tier = _str(entry, "tier", where)
        if tier not in tiers:
            raise SpecError(f"{where}: unknown tier {tier!r}")
        status = _str(entry, "status", where)
        if status not in BOX_STATUSES:
            raise SpecError(f"{where}: status {status!r} is not one of {', '.join(BOX_STATUSES)}")
        box_builds = tuple(_list(entry, "builds", where))
        for bid in box_builds:
            if bid not in builds:
                raise SpecError(f"{where}: unknown build {bid!r}")
        recipes = dict(entry.get("recipes", {}))
        box_modes = {}
        for bid, names in dict(entry.get("modes", {})).items():
            if bid not in box_builds:
                raise SpecError(f"{where}: modes for unlisted build {bid!r}")
            names = tuple(names) if isinstance(names, list) else ()
            unknown = [m for m in names if m not in builds[bid].modes]
            if not names or unknown:
                raise SpecError(f"{where}: modes for {bid} must be a non-empty subset of the build's modes")
            box_modes[bid] = names
        for bid in recipes:
            if bid not in box_builds:
                raise SpecError(f"{where}: recipe for unlisted build {bid!r}")
        memory = _num(entry, "memory_gib", where)
        nodes = int(entry.get("nodes", 1))
        usable = _num(entry, "usable_gib", where)
        if memory <= 0 or nodes < 1 or usable <= 0 or usable > memory * nodes:
            raise SpecError(f"{where}: usable_gib {usable} must be within memory_gib x nodes ({memory * nodes})")
        bandwidth = _num(entry, "bandwidth_gbs", where) if "bandwidth_gbs" in entry else None
        if bandwidth is not None and bandwidth <= 0:
            raise SpecError(f"{where}: bandwidth_gbs must be positive")
        _unique(boxes, xid, "box")
        boxes[xid] = Box(
            id=xid, tier=tier, title=_str(entry, "title", where), chip=_str(entry, "chip", where),
            backend=_str(entry, "backend", where), memory_gib=memory, usable_gib=usable, nodes=nodes,
            status=status, builds=box_builds,
            bandwidth_gbs=float(bandwidth) if bandwidth is not None else None, recipes=recipes,
            modes=box_modes,
        )

    suite = Suite(
        version=version, ladder=ladder, corpus_digests=history, tiers=tuple(tiers.values()), builds=builds,
        boxes=boxes, corpus=corpus, workloads=workloads, compilers=compilers,
    )
    _check_history(suite)
    return suite


def _check_history(suite: Suite) -> None:
    versions = [v for v, _ in suite.corpus_digests]
    if not versions or versions != sorted(set(versions)):
        raise SpecError(f"suite history versions must be strictly increasing, got {versions}")
    last_version, last_digest = suite.corpus_digests[-1]
    if last_version != suite.version:
        raise SpecError(f"suite version {suite.version} must equal the last history entry ({last_version})")
    actual = corpus_digest(suite)
    if actual != last_digest:
        raise SpecError(
            f"corpus_digest {actual} differs from suite history v{last_version} ({last_digest}); "
            "a corpus change needs a new suite version and history entry"
        )


def _digest_of(hashes) -> str:
    return hashlib.sha256("\n".join(sorted(hashes)).encode("utf-8")).hexdigest()


def _section(raw: dict, name: str, kind: type):
    value = raw.get(name)
    if not isinstance(value, kind) or not value:
        raise SpecError(f"missing or empty [{name}] section")
    return value


def _unique(seen: dict, key: str, what: str) -> None:
    if key in seen:
        raise SpecError(f"duplicate {what} id {key!r}")


def _kind(entry: dict, where: str) -> str:
    kind = _str(entry, "kind", where)
    if kind not in WORKLOAD_KINDS:
        raise SpecError(f"{where}: kind {kind!r} is not one of {', '.join(WORKLOAD_KINDS)}")
    return kind


def _str(entry: dict, key: str, where: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value:
        raise SpecError(f"{where}: {key} must be a non-empty string")
    return value


def _int(entry: dict, key: str, where: str) -> int:
    value = entry.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise SpecError(f"{where}: {key} must be an integer")
    return value


def _positive(entry: dict, key: str, where: str) -> int:
    value = _int(entry, key, where)
    if value <= 0:
        raise SpecError(f"{where}: {key} must be positive")
    return value


def _num(entry: dict, key: str, where: str) -> float:
    value = entry.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise SpecError(f"{where}: {key} must be a number")
    return float(value)


def _list(entry: dict, key: str, where: str) -> list:
    value = entry.get(key)
    if not isinstance(value, list):
        raise SpecError(f"{where}: {key} must be a list")
    return value
