"""Retrain after the 2026-12-14 rule fix (support-line ground units may attack
the enemy frontline). Everything trained or measured before was under the old
rule, so this redoes the chain in order, each stage resumable:

1. heur_data  greedy heuristic self-play under the new rule; end-of-turn
              features and the result (for refitting the board score)
2. heur_fit   logistic regression -> new weights (runs/v3/weights_fit.json)
3. heur_eval  greedy(new) vs greedy(v1) head to head, both vs rule. The new
              weights are adopted (data/heuristic_weights.json, which every
              agent, the MCTS and the demo then read) only if they score >= 50%
              head to head.
4. hmcts_eval heuristic MCTS (32 simulations) vs rule and vs greedy -- the
              headline numbers for the report under the new rule.
5. teacher    heuristic MCTS self-play games (the teacher), parallel processes
6. merge      one replay buffer
7. train      the old champion fine-tuned on the teacher -> runs/v3/student.pt
8. net_eval   student and old champion vs random / rule / greedy
(search_eval, run on its own: --stage search_eval) network + heuristic MCTS vs
              rule, vs greedy, and vs heuristic MCTS alone

Run from the repo root on the desktop (about 3-4 hours; GPU only for train):

    python tools/retrain_v3.py
    python tools/retrain_v3.py --stage hmcts_eval     # one stage

Results: runs/v3/retrain.log (summary lines) and runs/v3/summary.json.
Every evaluation is the paired meta-deck protocol (17 decks, 136 pairs, both
seats = 272 games, about +-6%).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "runs" / "v3"
WEIGHTS_FILE = ROOT / "data" / "heuristic_weights.json"
FIT_FEATURES = ("hq", "board", "units", "hand", "frontline", "lethal")
SEED = 20261214


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "retrain.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def summary_update(key: str, value) -> None:
    path = OUT / "summary.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[key] = value
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def run_parallel(commands: list[tuple[list[str], Path]], env: dict | None = None) -> None:
    procs = []
    for args, out in commands:
        handle = out.open("w", encoding="utf-8")
        procs.append((subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                       env={**os.environ, **(env or {})}), handle, out))
    for proc, handle, out in procs:
        code = proc.wait(); handle.close()
        if code != 0:
            raise SystemExit(f"failed (exit {code}); see {out}")


# ── parallel paired evaluation ─────────────────────────────────────────────
def _agent(spec: str, seed: int):
    from ai.agents import MCTSAgent, RandomAgent, RuleBasedAgent
    from ai.heuristic import WEIGHTS_V1, GreedyHeuristicAgent, HeuristicWeights
    if spec == "rule": return RuleBasedAgent()
    if spec == "random": return RandomAgent(seed)
    if spec == "greedy": return GreedyHeuristicAgent()
    if spec == "greedy_v1": return GreedyHeuristicAgent(HeuristicWeights(**WEIGHTS_V1))
    if spec.startswith("greedy_file:"):
        return GreedyHeuristicAgent(HeuristicWeights(**json.loads(Path(spec.split(":", 1)[1]).read_text(encoding="utf-8"))))
    if spec == "hmcts":
        from ai.observation import ObservationEncoder
        from simulator.cards.loader import CardDatabase
        encoder = ObservationEncoder(CardDatabase.from_file(ROOT / "data/source/kards_info_cards.json"))
        return MCTSAgent(None, encoder, 32, seed, heuristic_value_weight=1.0)
    if spec.startswith("nmcts:"):
        # Trained network + heuristic MCTS, 32 simulations: network priors and
        # values mixed with the board score (same settings as the self-play
        # floor and the demo): value 0.7 net + 0.3 heuristic, priors 0.5/0.5.
        import torch
        torch.set_num_threads(1)
        from ai.network import KARDSNet
        from ai.observation import ObservationEncoder
        from simulator.cards.loader import CardDatabase
        encoder = ObservationEncoder(CardDatabase.from_file(ROOT / "data/source/kards_info_cards.json"))
        model = KARDSNet.load_checkpoint(spec.split(":", 1)[1], device="cpu"); model.eval()
        return MCTSAgent(model, encoder, 32, seed, heuristic_value_weight=0.3, heuristic_prior_weight=0.5)
    raise ValueError(spec)


def _eval_chunk(job):
    candidate, opponent, seat, start, stop = job
    from itertools import combinations
    from ai.observation import ObservationEncoder
    from ai.replay_buffer import ReplayBuffer
    from ai.selfplay import SelfPlayRunner
    from simulator.cards.deck_code import load_meta_decks
    from simulator.cards.loader import CardDatabase
    cards = CardDatabase.from_file(ROOT / "data/source/kards_info_cards.json")
    schedule = list(combinations(load_meta_decks(cards), 2))[start:stop]
    cand, opp = _agent(candidate, SEED + start), _agent(opponent, SEED + 7 + start)
    runner = SelfPlayRunner(cards, ObservationEncoder(cards), ReplayBuffer(), seed=SEED + start)
    runner.run(len(schedule), *((cand, opp) if seat == "p1" else (opp, cand)), deck_schedule=schedule)
    return [(r["decks"][0 if seat == "p1" else 1], r["winner"] == seat, r["winner"] == "draw") for r in runner.game_records]


PAIRS = 136


def paired_eval(name: str, candidate: str, opponent: str, workers: int) -> float:
    report = OUT / f"eval_{name}.json"
    if report.exists():
        result = json.loads(report.read_text(encoding="utf-8"))
        log(f"{name}: {result['win_rate']:.1%} (cached)"); return result["win_rate"]
    import multiprocessing
    pairs = PAIRS; size = max(1, -(-pairs // max(1, workers)))
    jobs = [(candidate, opponent, seat, s, min(pairs, s + size)) for seat in ("p1", "p2") for s in range(0, pairs, size)]
    start = time.time()
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        rows = [row for chunk in pool.map(_eval_chunk, jobs) for row in chunk]
    per_deck: dict[str, list[int]] = {}
    for deck, won, _ in rows:
        per_deck.setdefault(deck, [0, 0]); per_deck[deck][0] += won; per_deck[deck][1] += 1
    wins = sum(w for _, w, _ in rows); draws = sum(d for _, _, d in rows)
    result = {"candidate": candidate, "opponent": opponent, "games": len(rows), "wins": wins, "draws": draws,
              "win_rate": wins / max(1, len(rows)), "seconds": round(time.time() - start),
              "per_deck": {k: v[0] / v[1] for k, v in sorted(per_deck.items())}}
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{name}: {candidate} vs {opponent} = {wins}/{len(rows)} = {result['win_rate']:.1%} ({result['seconds']}s)")
    return result["win_rate"]


# ── stages ─────────────────────────────────────────────────────────────────
def stage_heur_data(a) -> None:
    files = [OUT / f"heur_{k}.jsonl" for k in range(a.workers)]
    if all(f.exists() and f.stat().st_size > 0 for f in files):
        log("heur_data: exists, skipped"); return
    per = -(-a.heur_games // a.workers)
    log(f"heur_data: {a.workers} x {per} greedy games (v1 weights, new rule)")
    run_parallel([(["tools/experiments/gen_features.py", str(per), str(1214 + k), str(f)], OUT / f"heur_{k}.out")
                  for k, f in enumerate(files)], env={"KARDS_HEURISTIC_WEIGHTS": "none"})
    log("heur_data: done")


def stage_heur_fit(a) -> None:
    import numpy as np
    from ai.heuristic import FEATURES, WEIGHTS_V1
    target = OUT / "weights_fit.json"
    if target.exists():
        log("heur_fit: exists, skipped"); return
    rows = [json.loads(line) for k in range(a.workers) for line in (OUT / f"heur_{k}.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["y"] in (0, 1)]
    cols = [FEATURES.index(f) for f in FIT_FEATURES]
    X = np.array([[r["x"][c] for c in cols] for r in rows], dtype=float); y = np.array([r["y"] for r in rows], dtype=float)
    # L2-regularised logistic regression without intercept (Newton's method;
    # numpy only, so the desktop needs no scikit-learn). lambda = 1 matches C=1.
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-(X @ w)))
        grad = X.T @ (p - y) + w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + np.eye(len(w))
        step = np.linalg.solve(hess, grad); w -= step
        if np.abs(step).max() < 1e-8: break
    accuracy = float(((X @ w > 0) == (y > 0.5)).mean())
    old = np.array([WEIGHTS_V1[f] for f in FIT_FEATURES]) * 2 / 12.0
    old_accuracy = float(((X @ old > 0) == (y > 0.5)).mean())
    fitted = {f: round(float(v) * 12.0 / 2, 3) for f, v in zip(FIT_FEATURES, w)}
    fitted.update({"resources": 0.0, "deck": 0.0})
    target.write_text(json.dumps(fitted, indent=2), encoding="utf-8")
    log(f"heur_fit: {len(rows)} boards; accuracy new {accuracy:.3f} vs v1 {old_accuracy:.3f}; weights {fitted}")
    summary_update("weights_fit", {"boards": len(rows), "accuracy": accuracy, "v1_accuracy": old_accuracy, "weights": fitted})


def stage_heur_eval(a) -> None:
    fit = f"greedy_file:{OUT / 'weights_fit.json'}"
    h2h = paired_eval("greedy_new_vs_v1", fit, "greedy_v1", a.workers)
    new_rule = paired_eval("greedy_new_vs_rule", fit, "rule", a.workers)
    v1_rule = paired_eval("greedy_v1_vs_rule", "greedy_v1", "rule", a.workers)
    adopt = h2h >= 0.5
    if adopt:
        shutil.copy2(OUT / "weights_fit.json", WEIGHTS_FILE)
        log(f"heur_eval: ADOPTED new weights -> {WEIGHTS_FILE.relative_to(ROOT)} (vs v1 {h2h:.1%})")
    else:
        WEIGHTS_FILE.unlink(missing_ok=True)
        log(f"heur_eval: kept v1 weights (new vs v1 only {h2h:.1%})")
    summary_update("greedy", {"new_vs_v1": h2h, "new_vs_rule": new_rule, "v1_vs_rule": v1_rule, "adopted": adopt})


def stage_hmcts_eval(a) -> None:
    rule = paired_eval("hmcts_vs_rule", "hmcts", "rule", a.workers)
    greedy = paired_eval("hmcts_vs_greedy", "hmcts", "greedy", a.workers)
    summary_update("hmcts", {"vs_rule": rule, "vs_greedy": greedy, "weights": "data/heuristic_weights.json" if WEIGHTS_FILE.exists() else "v1"})


def stage_teacher(a) -> None:
    files = [OUT / f"replay_{k}.pkl" for k in range(a.workers)]
    if all(f.exists() for f in files):
        log("teacher: exists, skipped"); return
    per = -(-a.teacher_games // a.workers)
    log(f"teacher: {a.workers} x {per} heuristic-MCTS games")
    start = time.time()
    run_parallel([(["selfplay.py", "--search", "heuristic_mcts", "--episodes", str(per), "--meta-decks",
                    "--mcts-simulations", "32", "--temperature", "0.5", "--exploration-fraction", "0.1",
                    "--dirichlet-alpha", "0.3", "--device", "cpu", "--workers", "1", "--max-actions", "300",
                    "--replay", str(f), "--replay-capacity", "1000000", "--metrics", str(OUT / f"teacher_{k}.jsonl"),
                    "--progress-every", "25", "--seed", str(SEED + 1000 * k)], OUT / f"teacher_{k}.out")
                  for k, f in enumerate(files) if not f.exists()])
    log(f"teacher: done ({(time.time() - start) / 60:.0f} min)")


def stage_merge(a) -> None:
    from ai.replay_buffer import ReplayBuffer
    target = OUT / "replay.pkl"
    if target.exists():
        log("merge: exists, skipped"); return
    merged = ReplayBuffer(capacity=2_000_000, seed=0)
    for k in range(a.workers):
        merged.extend(ReplayBuffer.load(OUT / f"replay_{k}.pkl").examples)
    merged.save(target)
    log(f"merge: {len(merged)} examples")


def stage_train(a) -> None:
    student = OUT / "student.pt"
    if (OUT / "student.done").exists():
        log("train: done before, skipped"); return
    shutil.copy2(ROOT / a.start, student)
    log(f"train: student starts from {a.start}; {a.updates} updates, at most {a.passes} passes")
    subprocess.run([sys.executable, "train.py", "--replay", str(OUT / "replay.pkl"), "--model", str(student),
                    "--checkpoint", str(student), "--updates", str(a.updates), "--max-replay-passes", str(a.passes),
                    "--batch-size", "256", "--learning-rate", "0.0002", "--device", a.device,
                    "--metrics", str(OUT / "train_metrics.jsonl")], cwd=ROOT, check=True)
    (OUT / "student.done").write_text("ok", encoding="utf-8")
    log("train: done")


def stage_net_eval(a) -> None:
    results = {}
    for name, path in (("student", OUT / "student.pt"), ("old_champion", ROOT / a.start)):
        for opponent in ("random", "rule", "heuristic"):
            report = OUT / f"eval_{name}_{opponent}.json"
            if not report.exists():
                subprocess.run([sys.executable, "evaluate.py", "--model", str(path), "--opponent", opponent,
                                "--meta-decks", "--report", str(report)], cwd=ROOT, check=True, capture_output=True)
            results.setdefault(name, {})[opponent] = json.loads(report.read_text(encoding="utf-8"))["win_rate"]
    log("net_eval: " + json.dumps({k: {o: round(v, 3) for o, v in d.items()} for k, d in results.items()}))
    summary_update("network", results)
    if results["student"]["rule"] > results["old_champion"]["rule"]:
        shutil.copy2(OUT / "student.pt", OUT / "champion_v3.pt")
        log("net_eval: student is better vs rule -> runs/v3/champion_v3.pt")


def stage_search_eval(a) -> None:
    """Does the trained network help the search? Network + heuristic MCTS vs
    rule, vs greedy, and head to head against heuristic MCTS alone."""
    net = f"nmcts:{ROOT / a.search_model}"
    rule = paired_eval("nmcts_vs_rule", net, "rule", a.workers)
    greedy = paired_eval("nmcts_vs_greedy", net, "greedy", a.workers)
    h2h = paired_eval("nmcts_vs_hmcts", net, "hmcts", a.workers)
    summary_update("search", {"model": a.search_model, "nmcts_vs_rule": rule, "nmcts_vs_greedy": greedy, "nmcts_vs_hmcts": h2h})
    log("search_eval: " + ("network + MCTS beats heuristic MCTS alone" if h2h > 0.5 else "heuristic MCTS alone is at least as strong"))


STAGES = {"heur_data": stage_heur_data, "heur_fit": stage_heur_fit, "heur_eval": stage_heur_eval,
          "hmcts_eval": stage_hmcts_eval, "teacher": stage_teacher, "merge": stage_merge,
          "train": stage_train, "net_eval": stage_net_eval, "search_eval": stage_search_eval}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--workers", type=int, default=4, help="parallel CPU processes")
    parser.add_argument("--heur-games", type=int, default=1200)
    parser.add_argument("--teacher-games", type=int, default=2000)
    parser.add_argument("--start", default="runs/champion.pt", help="network to fine-tune")
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--passes", type=float, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pairs", type=int, default=136, help=argparse.SUPPRESS)  # quick checks only
    parser.add_argument("--search-model", default="runs/selfplay_v3/champion.pt", help="network for --stage search_eval")
    a = parser.parse_args()
    global PAIRS; PAIRS = a.pairs
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"retrain_v3 {a.stage}: {vars(a)}")
    for name in ([n for n in STAGES if n != "search_eval"] if a.stage == "all" else [a.stage]):
        STAGES[name](a)
    log("finished")


if __name__ == "__main__":
    main()
