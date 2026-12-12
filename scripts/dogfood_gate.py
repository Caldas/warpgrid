#!/usr/bin/env python3
"""Automated multi-turn agentic dogfood gate for WarpGrid releases.

Exercises the exact real-world coding-agent (omp) failure modes that unit tests
and single-turn benchmarks miss:
  1. Turn 1 (~16K ctx): structured tool calling (finish_reason == "tool_calls", valid JSON args)
  2. Interleaved BG call (~400 tok): verifies multi-slot routing does not clobber slot 0
  3. Turn 2 (~20K ctx): multi-turn role="tool" round-trip + prefix cache hit >= min_cache_ratio
  4. Turn 3 (~28K ctx): sustained long-context decode with no speed cliff (e.g. 39 -> 3 tok/s)
  5. /metrics check: zero server errors and zero leaked active slots
"""

import argparse
import concurrent.futures
import json
import random
import statistics
import sys
import time
import urllib.error
import urllib.request


def http_json(url: str, payload: dict | None = None, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(base_url: str, payload: dict, timeout: int = 240) -> dict:
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    t_first = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict] = {}
    finish_reason = None
    usage = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content") or delta.get("tool_calls"):
                if t_first is None:
                    t_first = time.monotonic()
                chunks += 1
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning"):
                reasoning_parts.append(delta["reasoning"])
            elif delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                cur = tool_calls_by_idx.setdefault(
                    idx, {"id": f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]

    t_end = time.monotonic()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(1e-6, t_end - (t_first if t_first is not None else t0))
    comp_toks = int(usage.get("completion_tokens") or chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    tps = max(0, comp_toks - 1) / gen_s if comp_toks > 1 else (comp_toks / max(1e-6, t_end - t0))

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_by_idx[k] for k in sorted(tool_calls_by_idx)],
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_s": ttft_s,
        "tps": tps,
    }


def make_code_filler(section_id: int, approx_tokens: int) -> str:
    unit = (
        f"// Module {section_id}: WarpGrid scheduler & KV block allocator notes.\n"
        "int compute_block_offset(int slot_id, int pos, int cap) {\n"
        "    return (slot_id * cap) + (pos & (cap - 1));\n"
        "}\n"
    )
    # ~32 tokens per unit
    reps = max(1, approx_tokens // 32)
    return "\n".join(f"// block_{section_id}_{i}\n{unit}" for i in range(reps))


def main() -> int:
    ap = argparse.ArgumentParser(description="WarpGrid multi-turn agentic release dogfood gate")
    ap.add_argument("--url", required=True, help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /models if omitted)")
    ap.add_argument("--turn1-tokens", type=int, default=16000, help="Approx prompt tokens for Turn 1 (default: 16000)")
    ap.add_argument("--turn3-extra-tokens", type=int, default=8000, help="Extra tokens added on Turn 3 (default: 8000)")
    ap.add_argument("--min-cache-ratio", type=float, default=0.65, help="Minimum cached/prompt ratio on Turn 2+ (default: 0.65)")
    ap.add_argument("--min-tps", type=float, default=12.0, help="Minimum decode tok/s floor on Turn 3 (default: 12.0)")
    ap.add_argument("--min-speed-retention", type=float, default=0.35, help="Turn 3 tps / Turn 1 tps floor (default: 0.35)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0)")
    ap.add_argument(
        "--multi-dev",
        default="",
        help="Optional comma-separated staggered multi-dev phases for larger boxes, e.g. '2,4,8' (default: off)",
    )
    ap.add_argument("--multi-dev-turns", type=int, default=3, help="Turns per dev in --multi-dev phases (default: 3)")
    ap.add_argument("--arrival-window", type=float, default=4.0, help="Jittered dev arrival window in seconds (default: 4.0)")
    ap.add_argument("--think-min", type=float, default=0.4, help="Min inter-turn think/tool jitter in seconds (default: 0.4)")
    ap.add_argument("--think-max", type=float, default=2.2, help="Max inter-turn think/tool jitter in seconds (default: 2.2)")
    ap.add_argument("--jitter-seed", type=int, default=42, help="Deterministic RNG seed for arrival/think jitter (default: 42)")
    args = ap.parse_args()

    base_url = args.url.rstrip("/")
    model = args.model
    if not model:
        models_resp = http_json(f"{base_url}/models", timeout=15)
        data = models_resp.get("data") or []
        if not data:
            print("FAIL: /models returned no models", file=sys.stderr)
            return 1
        model = data[0]["id"]
    print(f"[dogfood] Target: {base_url}  model={model}")

    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Execute a shell command in the repository.",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string", "description": "Shell command to run"}},
                    "required": ["command"],
                },
            },
        }
    ]

    sys_prompt = "You are a concise coding agent. Always use the bash tool when asked to run a command.\n\n" + make_code_filler(
        1, args.turn1_tokens
    )
    failures: list[str] = []

    # --- Turn 1: ~16K context + tool call ---
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Run `git status --short` using the bash tool."},
    ]
    r1 = stream_chat(base_url, {"model": model, "temperature": args.temperature, "max_tokens": 512, "tools": tools, "messages": msgs})
    print(
        f"[dogfood] Turn 1 (tool): prompt={r1['prompt_tokens']} cached={r1['cached_tokens']} "
        f"gen={r1['completion_tokens']} ttft={r1['ttft_s']:.2f}s tps={r1['tps']:.2f} "
        f"finish={r1['finish_reason']} tool_calls={len(r1['tool_calls'])}"
    )
    if r1["finish_reason"] != "tool_calls" or not r1["tool_calls"]:
        failures.append(f"Turn 1 expected finish_reason='tool_calls' with >=1 call, got finish={r1['finish_reason']} calls={len(r1['tool_calls'])}")
    else:
        tc0 = r1["tool_calls"][0]
        if tc0["function"]["name"] != "bash":
            failures.append(f"Turn 1 expected tool name 'bash', got {tc0['function']['name']!r}")
        try:
            parsed_args = json.loads(tc0["function"]["arguments"])
            if not isinstance(parsed_args, dict) or "command" not in parsed_args:
                failures.append(f"Turn 1 tool arguments missing 'command': {parsed_args!r}")
        except Exception as exc:
            failures.append(f"Turn 1 tool arguments not valid JSON ({exc}): {tc0['function']['arguments']!r}")

    # --- Interleaved BG call (~400 tokens, zero shared prefix) ---
    bg_msgs = [{"role": "user", "content": "Give a 4-word title for a repository audit session."}]
    r_bg = stream_chat(base_url, {"model": model, "temperature": args.temperature, "max_tokens": 64, "messages": bg_msgs})
    print(
        f"[dogfood] BG call:       prompt={r_bg['prompt_tokens']} cached={r_bg['cached_tokens']} "
        f"gen={r_bg['completion_tokens']} ttft={r_bg['ttft_s']:.2f}s tps={r_bg['tps']:.2f} finish={r_bg['finish_reason']}"
    )
    if r_bg["completion_tokens"] < 1:
        failures.append("BG call returned 0 completion tokens")

    # --- Turn 2: tool result round-trip + prefix cache check ---
    tc_hist = r1["tool_calls"] if r1["tool_calls"] else [
        {"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"git status --short\"}"}}
    ]
    msgs.append({"role": "assistant", "content": r1["content"], "tool_calls": tc_hist})
    msgs.append({"role": "tool", "tool_call_id": tc_hist[0]["id"], "content": "M scripts/release.sh\n?? scripts/dogfood_gate.py\n"})
    msgs.append({"role": "user", "content": "Acknowledge the git status output in one sentence."})
    r2 = stream_chat(base_url, {"model": model, "temperature": args.temperature, "max_tokens": 256, "tools": tools, "messages": msgs})
    hit2 = r2["cached_tokens"] / max(1, r2["prompt_tokens"])
    print(
        f"[dogfood] Turn 2 (cache): prompt={r2['prompt_tokens']} cached={r2['cached_tokens']} ({hit2*100:.1f}%) "
        f"gen={r2['completion_tokens']} ttft={r2['ttft_s']:.2f}s tps={r2['tps']:.2f} finish={r2['finish_reason']}"
    )
    if hit2 < args.min_cache_ratio:
        failures.append(f"Turn 2 prefix cache hit {hit2*100:.1f}% < floor {args.min_cache_ratio*100:.1f}% (BG call clobbered slot 0 or cache disabled)")

    # --- Turn 3: ~28K sustained decode & speed-cliff check ---
    msgs.append({"role": "assistant", "content": r2["content"] or "Acknowledged."})
    msgs.append(
        {
            "role": "user",
            "content": make_code_filler(3, args.turn3_extra_tokens)
            + "\n\nWrite a concise 4-bullet summary of how compute_block_offset works.",
        }
    )
    r3 = stream_chat(base_url, {"model": model, "temperature": args.temperature, "max_tokens": 256, "tools": tools, "messages": msgs})
    hit3 = r3["cached_tokens"] / max(1, r3["prompt_tokens"])
    print(
        f"[dogfood] Turn 3 (28K):  prompt={r3['prompt_tokens']} cached={r3['cached_tokens']} ({hit3*100:.1f}%) "
        f"gen={r3['completion_tokens']} ttft={r3['ttft_s']:.2f}s tps={r3['tps']:.2f} finish={r3['finish_reason']}"
    )
    if hit3 < args.min_cache_ratio * 0.8:
        failures.append(f"Turn 3 prefix cache hit {hit3*100:.1f}% < floor {args.min_cache_ratio*80:.1f}%")
    if r3["tps"] < args.min_tps:
        failures.append(f"Turn 3 decode speed {r3['tps']:.2f} tok/s < floor {args.min_tps:.2f} tok/s")
    if r1["tps"] > 0 and (r3["tps"] / r1["tps"]) < args.min_speed_retention:
        failures.append(
            f"Turn 3 speed cliff detected: {r3['tps']:.2f} tok/s vs Turn 1 {r1['tps']:.2f} tok/s "
            f"(retention={r3['tps']/r1['tps']:.2f} < {args.min_speed_retention:.2f})"
        )

    # --- Optional jittered multi-dev staggered concurrency phases (for larger boxes) ---
    if args.multi_dev.strip():
        phases = [int(x.strip()) for x in args.multi_dev.split(",") if x.strip()]
        shared_sys = (
            "You are a concise coding agent reviewing WarpGrid. Always use the bash tool when asked to run a command.\n\n"
            + make_code_filler(10, 2000)
        )

        def run_dev_session(phase_idx: int, dev_id: int) -> list[tuple[str, int, dict]]:
            rng = random.Random(args.jitter_seed + phase_idx * 1009 + dev_id * 37)
            time.sleep(rng.uniform(0.0, max(0.0, args.arrival_window)))
            dev_ctx = f"[Dev #{dev_id} workspace]\n" + make_code_filler(100 + dev_id, 2400)
            dmsgs: list[dict] = [
                {"role": "system", "content": shared_sys},
                {
                    "role": "user",
                    "content": f"{dev_ctx}\nRun `git log -1 --oneline -- src/dev_{dev_id}.cpp` using the bash tool.",
                },
            ]
            out: list[tuple[str, int, dict]] = []
            d1 = stream_chat(
                base_url,
                {"model": model, "temperature": args.temperature, "max_tokens": 160, "tools": tools, "messages": dmsgs},
            )
            out.append(("T1_tool", dev_id, d1))
            tc = d1["tool_calls"] if d1["tool_calls"] else [
                {"id": f"call_{dev_id}_1", "type": "function", "function": {"name": "bash", "arguments": f'{{"command":"git log -1 --oneline -- src/dev_{dev_id}.cpp"}}'}}
            ]
            dmsgs.append({"role": "assistant", "content": d1["content"], "tool_calls": tc})
            dmsgs.append({"role": "tool", "tool_call_id": tc[0]["id"], "content": f"abc{dev_id:04d} verified ring_offset invariant for dev_{dev_id}"})
            for turn_i in range(2, args.multi_dev_turns + 1):
                time.sleep(rng.uniform(max(0.0, args.think_min), max(args.think_min, args.think_max)))
                if turn_i == 2:
                    dmsgs.append({"role": "user", "content": f"Acknowledge the commit for dev #{dev_id} in one sentence."})
                else:
                    dmsgs.append({"role": "user", "content": f"Turn {turn_i}: Give 2 short bullets on compute_block_offset for dev #{dev_id}."})
                dt = stream_chat(
                    base_url,
                    {"model": model, "temperature": args.temperature, "max_tokens": 160, "tools": tools, "messages": dmsgs},
                )
                out.append((f"T{turn_i}", dev_id, dt))
                dmsgs.append({"role": "assistant", "content": dt["content"] or "Done."})
            return out

        for p_idx, n_devs in enumerate(phases):
            print(
                f"\n[dogfood] Multi-dev phase: {n_devs} jittered devs "
                f"(arrival=0..{args.arrival_window:.1f}s, think={args.think_min:.1f}..{args.think_max:.1f}s, "
                f"{args.multi_dev_turns} turns/dev = {n_devs * args.multi_dev_turns} reqs)",
                flush=True,
            )
            pt0 = time.monotonic()
            phase_res: list[tuple[str, int, dict]] = []
            phase_errs: list[tuple[int, str]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_devs) as ex:
                futs = {ex.submit(run_dev_session, p_idx, i): i for i in range(n_devs)}
                for fut in concurrent.futures.as_completed(futs):
                    did = futs[fut]
                    try:
                        phase_res.extend(fut.result())
                    except Exception as exc:
                        phase_errs.append((did, repr(exc)))
            pwall = max(1e-6, time.monotonic() - pt0)
            t1_list = [r for tag, _, r in phase_res if tag == "T1_tool"]
            fu_list = [r for tag, _, r in phase_res if tag != "T1_tool"]

            def valid_bash_tool_call(r: dict) -> bool:
                if r["finish_reason"] != "tool_calls" or not r["tool_calls"]:
                    return False
                tc0 = r["tool_calls"][0]
                if (tc0.get("function") or {}).get("name") != "bash":
                    return False
                try:
                    parsed = json.loads((tc0.get("function") or {}).get("arguments") or "")
                    return isinstance(parsed, dict) and "command" in parsed
                except Exception:
                    return False

            tool_ok = sum(1 for r in t1_list if valid_bash_tool_call(r))
            fu_ok = sum(
                1 for r in fu_list
                if r["completion_tokens"] >= 1 and r["finish_reason"] in ("stop", "length", "tool_calls")
            )
            tot_gen = sum(r["completion_tokens"] for _, _, r in phase_res)
            ttfts = [r["ttft_s"] for _, _, r in phase_res]
            tpss = [r["tps"] for _, _, r in phase_res if r["tps"] > 0]
            crates = [100.0 * r["cached_tokens"] / max(1, r["prompt_tokens"]) for r in fu_list]
            p90 = sorted(ttfts)[min(len(ttfts) - 1, int(0.9 * len(ttfts)))] if ttfts else 0.0
            print(
                f"[dogfood]   Completed={len(phase_res)}/{n_devs * args.multi_dev_turns} in {pwall:.1f}s | "
                f"errors={len(phase_errs)} | T1_tool_calls={tool_ok}/{len(t1_list)} | followups_ok={fu_ok}/{len(fu_list)}",
                flush=True,
            )
            if ttfts and tpss:
                print(
                    f"[dogfood]   TTFT med={statistics.median(ttfts):.2f}s p90={p90:.2f}s max={max(ttfts):.2f}s | "
                    f"decode med={statistics.median(tpss):.2f} tok/s | agg_wall={tot_gen / pwall:.2f} tok/s ({tot_gen} tok)",
                    flush=True,
                )
            if crates:
                print(f"[dogfood]   Follow-up cache hit: med={statistics.median(crates):.1f}% max={max(crates):.1f}%", flush=True)
            if phase_errs:
                failures.append(f"Multi-dev n={n_devs} had {len(phase_errs)} request error(s): {phase_errs[0]}")
            if len(phase_res) != n_devs * args.multi_dev_turns:
                failures.append(f"Multi-dev n={n_devs} completed {len(phase_res)}/{n_devs * args.multi_dev_turns} turns")
            if tool_ok < len(t1_list):
                failures.append(f"Multi-dev n={n_devs} T1 valid bash tool_calls {tool_ok}/{len(t1_list)} < 100%")
            if fu_ok < len(fu_list):
                failures.append(f"Multi-dev n={n_devs} valid non-empty follow-up turns {fu_ok}/{len(fu_list)} < 100%")

    # --- Metrics check (best-effort) ---
    metrics_url = base_url[:-3] + "/metrics" if base_url.endswith("/v1") else base_url + "/metrics"
    try:
        with urllib.request.urlopen(metrics_url, timeout=5) as resp:
            mtext = resp.read().decode("utf-8", errors="replace")
        for ln in mtext.splitlines():
            if ln.startswith("warpgrid_requests_errors_total "):
                errs = float(ln.split()[1])
                if errs > 0:
                    failures.append(f"Server reported warpgrid_requests_errors_total={errs}")
            elif ln.startswith("warpgrid_active_slots "):
                active = float(ln.split()[1])
                if active > 0:
                    failures.append(f"Server leaked active slots: warpgrid_active_slots={active}")
    except Exception:
        pass

    if failures:
        print("\n[dogfood] FAILED:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print("\n[dogfood] ALL GATES PASSED (tool calling, prefix cache, multi-slot isolation, sustained 28K speed).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
