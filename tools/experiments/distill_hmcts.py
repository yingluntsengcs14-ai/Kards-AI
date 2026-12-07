"""Distill the heuristic MCTS (84% vs rule) into the network (2026-12-07).

Self-play has plateaued at ~72% vs rule since step 26000: its training targets
are only as good as the network+heuristic search that makes them. This
experiment uses the strongest player we have as the teacher instead:

1. gen   -- network-free heuristic MCTS (32 simulations) plays both sides on the
            17 meta decks; several processes in parallel (CPU only).
2. merge -- one replay buffer.
3. train -- the current champion is copied to a student and trained on the
            teacher's visit distributions (policy) and game results (value).
4. eval  -- paired meta evaluation (272 games each) vs random, rule, heuristic.

Everything lives in runs/distill/ (runs/champion.pt is only read). Each stage
skips work already done, so the command can simply be run again after a stop.

    python tools/experiments/distill_hmcts.py                 # whole pipeline
    python tools/experiments/distill_hmcts.py --stage eval    # one stage

Stop-loss: if the student does not beat ~75% vs rule, keep the old champion.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "distill"


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "distill.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def run(args: list[str]) -> None:
    log("run: " + " ".join(args))
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def stage_gen(a) -> None:
    per = -(-a.games // a.processes)
    procs = []
    for k in range(a.processes):
        replay = OUT / f"replay_{k}.pkl"
        if replay.exists():
            log(f"gen {k}: {replay.name} exists, skipped"); continue
        cmd = [sys.executable, "selfplay.py", "--search", "heuristic_mcts", "--episodes", str(per), "--meta-decks",
               "--mcts-simulations", str(a.simulations), "--temperature", str(a.temperature),
               "--exploration-fraction", "0.1", "--dirichlet-alpha", "0.3", "--device", "cpu", "--workers", "1",
               "--max-actions", "300", "--replay", str(OUT / f"replay_{k}.tmp.pkl"), "--replay-capacity", "1000000",
               "--metrics", str(OUT / f"selfplay_{k}.jsonl"), "--progress-every", "25", "--seed", str(20261207 + 1000 * k)]
        handle = (OUT / f"gen_{k}.out").open("w", encoding="utf-8")
        procs.append((k, subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT), handle))
        log(f"gen {k}: {per} games started")
    start = time.time()
    for k, proc, handle in procs:
        code = proc.wait(); handle.close()
        if code != 0:
            raise SystemExit(f"gen {k} failed (exit {code}); see runs/distill/gen_{k}.out")
        (OUT / f"replay_{k}.tmp.pkl").replace(OUT / f"replay_{k}.pkl")
        log(f"gen {k}: done ({(time.time() - start) / 60:.0f} min)")


def stage_merge(a) -> None:
    from ai.replay_buffer import ReplayBuffer
    target = OUT / "replay.pkl"
    if target.exists():
        log("merge: replay.pkl exists, skipped"); return
    merged = ReplayBuffer(capacity=2_000_000, seed=0)
    for k in range(a.processes):
        part = ReplayBuffer.load(OUT / f"replay_{k}.pkl")
        merged.extend(list(part.examples if hasattr(part, "examples") else part.buffer))
    merged.save(target)
    log(f"merge: {len(merged)} examples")


def stage_train(a) -> None:
    student = OUT / f"{a.student}.pt"
    if (OUT / f"{a.student}.done").exists():
        log("train: already done, skipped"); return
    shutil.copy2(ROOT / a.start, student)
    log(f"train: student starts from {a.start}")
    run(["train.py", "--replay", str(OUT / "replay.pkl"), "--model", str(student), "--checkpoint", str(student),
         "--updates", str(a.updates), "--max-replay-passes", str(a.passes), "--batch-size", "256",
         "--learning-rate", str(a.lr), "--device", a.device, "--metrics", str(OUT / "train_metrics.jsonl")])
    (OUT / f"{a.student}.done").write_text("ok", encoding="utf-8")


def stage_eval(a) -> None:
    results = {}
    for name, path in ((a.student, OUT / f"{a.student}.pt"), ("champion", ROOT / a.start)):
        for opponent in ("random", "rule", "heuristic"):
            report = OUT / f"eval_{name}_{opponent}.json"
            if not report.exists():
                run(["evaluate.py", "--model", str(path), "--opponent", opponent, "--meta-decks", "--report", str(report)])
            data = json.loads(report.read_text(encoding="utf-8"))
            results.setdefault(name, {})[opponent] = data.get("win_rate")
    (OUT / f"summary_{a.student}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log("summary: " + json.dumps(results))
    student_rule = results[a.student]["rule"] or 0
    log("verdict: " + ("student beats the stop-loss (>= 75% vs rule)" if student_rule >= 0.75 else
                       "student below 75% vs rule: keep the old champion"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", "gen", "merge", "train", "eval"), default="all")
    parser.add_argument("--games", type=int, default=2000, help="~75 examples per game; 2000 games = ~3 GB replay")
    parser.add_argument("--processes", type=int, default=4, help="parallel teacher processes (CPU cores)")
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.5, help="move sampling from visits; policy target is unchanged")
    parser.add_argument("--start", default="runs/champion.pt")
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--passes", type=float, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--student", default="student", help="name of the trained copy (runs/distill/<name>.pt); "
                        "use a new name to try other training settings on the same teacher games")
    a = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"distill_hmcts {a.stage}: {vars(a)}")
    stages = {"gen": stage_gen, "merge": stage_merge, "train": stage_train, "eval": stage_eval}
    for name in (stages if a.stage == "all" else [a.stage]):
        stages[name](a)
    log("finished")


if __name__ == "__main__":
    main()
