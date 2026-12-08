# Standard benchmark suite

`BENCHMARKS.md` and the "Measured results" block of `docs/COMMUNITY_BENCHMARKS.md` are generated. Do not edit
them by hand. They are rendered from two inputs:

- `bench/suite.toml`: the suite definition. It holds the tiers, boxes, model builds, workloads, compile checks
  and the frozen prompt corpus in `bench/corpus/`.
- `bench/results/<tier>/<box>/<build>/<version>.json`: one result file per box, build and `warpgrid` version.

## What the suite measures

Each box runs the workloads of its tier (`prose` and `code`) in every mode it declares for a build. Each run goes
up the concurrency ladder `c=1, 8, 32, 64`. Steps that do not fit in the box's usable memory are dropped: the
capacity is computed from the build's footprint and KV size per token.

- **Prose and code speed:** HTTP SSE wall throughput, pure decode, median TTFT, and prefill at `c=1`. All runs
  use `temp=0`, thinking off, and a unique prefix salt per request.
- **Code compile check:** after the speed ladder, a separate `c=1` pass asks each code prompt once more and runs
  the reply through the language's compile command in `suite.toml`. The score is recorded on the `c=1` code run.
  The replies timed on the ladder are not compiled. A compiler that is not installed is reported in the result
  notes and is not counted as a failure.

Long-context NIAH, multi-turn sessions and peak RSS are not part of the standard suite. The figures measured for
them before the suite existed are kept as `legacy` results.

## Between releases: measure a box

1. Check out the release tag (or the commit to measure) on the box. The tree must be clean: the runner records
   `git describe` and refuses a dirty tree.
2. Put the checkpoints where the box's recipe expects them (`MODEL_DIR`, and `DFLASH2_DIR` for `dflash2`; see
   [RECIPES.md](../RECIPES.md)).
3. Run the suite for each build the box lists:

   ```bash
   python3 -m bench.run --box macmini-m4-16gb --build qwen4-35b-a3b-q3
   ```

   The runner starts the box's recipe once per mode, sized for the longest workload. It waits for the server,
   runs every workload over the capped ladder and writes the result file. To measure a server that is already
   running, pass `--attach http://127.0.0.1:8080 --mode <mode>` (one mode per run). A later run for the same
   version merges into the file. The merge is refused if the version, suite, provenance, box or build differ.
4. Compare with the previous release:

   ```bash
   python3 -m bench.store compare --box macmini-m4-16gb --build qwen4-35b-a3b-q3 --version v0.7.6
   ```

   A change worse than the noise band (5% by default) is flagged as a regression.
5. Regenerate the documents and check them:

   ```bash
   make bench-render
   make bench-check
   ```

6. Commit the new result file and both documents together.

## Changing the suite

The prompt corpus is frozen. Every prompt file is pinned by its SHA-256, and `[[suite.history]]` records each
suite version with its corpus digest. To change a prompt, a workload or the corpus, bump `[suite] version` and
append a history entry with the new digest. Results from different suite versions are never compared.

Add a box by adding a `[[box]]` entry with its tier, memory, usable memory, builds, modes and recipes. A box
with `status = "planned"` is listed in the matrix with no results.

## Legacy results

Files with `"provenance": "legacy"` hold figures that were measured by hand before the suite existed. Each one
names its source and keeps its original commit, shape and notes. These files may use free mode and workload
labels and `[low, high]` ranges. They are never compared with suite results. A suite run on the same box
supersedes them as the latest result, and the legacy tables stay in the document as history.

## Checks

- `make bench-test`: unit tests for the spec, store, runner and renderer (part of `make test`).
- `make bench-check`: validates every result file and fails if either document differs from a fresh render.
  CI runs both (`.github/workflows/bench.yml`).
