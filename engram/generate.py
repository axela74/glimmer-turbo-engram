"""Single-turn Muse chat or raw completion, one KV context per alpha."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from build_l1 import SHARD, require
from check_v3 import load
from muse_vocab import DEFAULT_MODEL, prepare


def chat(text, effort):
    # Pinned GGUF template subset: one user, no tools, date or system override.
    strength = dict(low=8, medium=32, high=256, xhigh=512)[effort]
    safe = text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    return f"""<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Reasoning strength: {strength}.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "user".<|eot|><|start|>user<|message|>{safe}<|eot|><|start|>assistant"""


def weights(a, tmp):
    with (tmp / "bundle").open("wb") as stream:
        _, _, _, _, plan = prepare(a.model, a.dir, stream)
    require(not plan["tables_in_place"]["1"]["missing"], "Full L1 shard required")
    w = load(a.adapter)
    with (tmp / "weights").open("wb") as f:
        f.write(struct.pack("<4f", w["gamma"], w["bias"], w["tau"], w["eps"]))
        for key in ("wk", "wv"):
            for block in np.array_split(w[key], 26):
                (block.astype("<u4") << 16).view("<f4").tofile(f)
        for key in ("ne", "nh", "nk"):
            w[key].tofile(f)


def answer(raw, plain):
    if plain:
        return raw
    # The generation prompt already ends in the assistant header.
    marker = "<|start|>assistant to=user<|message|>"
    _, sep, body = ("<|start|>assistant"+raw).rpartition(marker)
    return body.split("<|eom|>")[0].strip() if sep else ""


def compare(runs, a):
    base = next((r for r in runs if r["alpha"] == 0), None)
    for r in runs:
        r["text"] = answer(r["raw"], a.raw)
    for r in runs:
        if base is not None:
            common = 0
            for x, y in zip(base["ids"], r["ids"]):
                if x != y:
                    break
                common += 1
            r["common_prefix_tokens"] = common
            r["same_ids"] = base["ids"] == r["ids"]
            r["same_answer"] = r["text"] == base["text"] if r["text"] and base["text"] else None
        pp, tg = r["prefill"], r["decode"]
        for phase in (pp, tg):
            if a.no_trace or not r["alpha"]:
                phase.update(active=None, gates=None)
            else:
                gates = [g for _, g in phase["gates"]]
                phase["mean_open_gate"] = sum(gates)/len(gates) if gates else 0
                phase["active_pct"] = 100*len(gates)/max(1, phase["valid"])
        print(f"alpha={r['alpha']:g} {r['finish']} out={r['generated']} "
              f"prefill={pp['tok_s']:.2f} decode={tg['tok_s']:.2f} tok/s "
              f"TTFT={r['ttft_s']:.3f}s lookup_pp={pp['lookup_s']:.4f}s "
              f"lookup_tg={tg['lookup_s']:.4f}s active={pp['active']}/{tg['active']} "
              f"common_prefix={r.get('common_prefix_tokens')}")
        print(r["text"] or "[Nessuna risposta visibile]")
    if not a.save_raw:
        for r in runs:
            del r["raw"], r["ids"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--file", type=Path)
    p.add_argument("--raw", action="store_true", help="Plain continuation without chat formatting")
    p.add_argument("--effort", choices=["low","medium","high","xhigh"], default="medium")
    p.add_argument("--alphas", default="0,0.5,1", help="Comma-separated, in execution order")
    p.add_argument("--seed", type=int, default=41)
    p.add_argument("--temperature", type=float, default=0)
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--no-trace", action="store_true")
    p.add_argument("--save-raw", action="store_true", help="Include generated IDs and all channels")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--dir", type=Path, default=Path("models/engram/deepseek"))
    p.add_argument("--adapter", type=Path,
                   default=Path("models/engram/muse_engram_l1_graft_v3.safetensors"))
    p.add_argument("--exe", type=Path, default=Path("build-v3/bin/muse-generate"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    require(a.exe.is_file(), "Build with bash engram/phase_b/build.sh")
    require(not a.out.exists(), "Use a fresh output directory")
    text = a.file.read_text(encoding="utf8") if a.file else a.prompt
    require(0 < len(text.encode()) <= 1000000, "Invalid prompt length")
    alphas = [float(x) for x in a.alphas.split(",")]
    require(all(0 <= x <= 1 and (x == 0 or np.float32(x) > 0) for x in alphas), "Invalid alpha")
    require(0 <= a.seed < 4294967295 and 0 <= a.temperature <= 100 and
            0 < a.top_p <= 1 and 0 <= a.top_k <= 202048, "Invalid sampling options")
    require(1 <= a.chunk <= 512 and 1 <= a.workers <= 32 and
            1 <= a.max_tokens <= 32768, "Invalid generation limits")
    cfg = dict(model=str(a.model), shard=str(a.dir / SHARD), adapter=str(a.adapter),
               prompt=text if a.raw else chat(text,a.effort), chat=not a.raw,
               effort=None if a.raw else a.effort, cpu=a.cpu, alphas=alphas, seed=a.seed,
               temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
               max_tokens=a.max_tokens, chunk=a.chunk, workers=a.workers, trace=not a.no_trace)
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        if any(alphas):
            weights(a,tmp)
        (tmp/"config.json").write_text(json.dumps(cfg), encoding="utf8")
        a.out.mkdir(mode=0o700,parents=True,exist_ok=False)
        with (a.out/"engine.log").open("w") as log:
            result = subprocess.run([a.exe.resolve(),tmp],stderr=log)
        path = tmp/"runs.jsonl"
        runs = [json.loads(line) for line in path.read_text().split("\n") if line] if path.exists() else []
        compare(runs,a)
        (a.out/"report.json").write_text(json.dumps(dict(config=cfg,runs=runs),
                                                   ensure_ascii=False,indent=2),encoding="utf8")
        require(result.returncode == 0 and len(runs) == len(alphas),
                f"Incomplete run. Check {a.out/'engine.log'}")
    print("Report",a.out/"report.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError,OSError) as exc:
        raise SystemExit(f"B1 failed: {exc}")
