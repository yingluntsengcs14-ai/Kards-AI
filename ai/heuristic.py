"""Hand-designed board evaluation and a greedy agent built on it (2026-11-25).

Inspired by the board score of Piotrowski & Mittenentzwei used in the NTNU
Hearthstone thesis (GP + MCTS, 2020): score each side's resources, take
"mine minus theirs", squash to [-1, 1]. Uses:

* ``GreedyHeuristicAgent``: tries every legal action on a cloned state and
  plays the one whose resulting board scores best -- a fast, training-free
  baseline that understands what an action does to the board.
* ``evaluate`` can later be blended into MCTS leaf values.

Weights are hand-set starting values; they are meant to be refit (logistic
regression on self-play outcomes, or an evolutionary search on win rate).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Sequence

from ai.agents import BaseAgent
from ai.card_features import KEYWORDS, KEYWORD_INDEX, static_features
from simulator.actions.action import Action, PassAction
from simulator.cards.loader import CardDatabase
from simulator.core.game import Simulator
from simulator.core.state import GameState, PlayerState, UnitState

FEATURES = ("hq", "board", "units", "hand", "frontline", "lethal", "resources", "deck")
_GUARD, _BLITZ = KEYWORD_INDEX + KEYWORDS.index("guard"), KEYWORD_INDEX + KEYWORDS.index("blitz")


# 2026-11-25 regression weights (old rules: support-line ground units could
# not attack the frontline). Kept as the baseline the refit is compared with.
WEIGHTS_V1 = {"hq": 2.419, "board": 0.044, "units": 0.332, "hand": 0.198, "frontline": 3.474,
              "lethal": 2.435, "resources": 0.0, "deck": 0.0}
# 2026-12-14: a refit (tools/retrain_v3.py) writes data/heuristic_weights.json;
# when present it becomes the default everywhere (agents, MCTS, demo).
# KARDS_HEURISTIC_WEIGHTS=<path> points elsewhere; =none forces WEIGHTS_V1.
_WEIGHTS_FILE = Path(os.environ.get("KARDS_HEURISTIC_WEIGHTS") or Path(__file__).resolve().parents[1] / "data/heuristic_weights.json")


def _default_weights() -> dict:
    values = dict(WEIGHTS_V1)
    try:
        if str(_WEIGHTS_FILE).lower() != "none" and _WEIGHTS_FILE.exists():
            loaded = json.loads(_WEIGHTS_FILE.read_text(encoding="utf-8"))
            values.update({k: float(v) for k, v in loaded.items() if k in values})
    except (OSError, ValueError):
        pass
    return values


_D = _default_weights()


@dataclass
class HeuristicWeights:
    # Defaults: WEIGHTS_V1, overridden by data/heuristic_weights.json (see above).
    # Hand-set v0 (hq 3, board 1, units 0.5, hand 0.6, frontline 2, lethal 15):
    # 69.1% vs rule; regression v1: 76.1% vs rule, 59.6% vs v0 (old rules).
    hq: float = _D["hq"]                # per sqrt(HQ health): losing the last points hurts most
    board: float = _D["board"]          # per point of attack + defense on the battlefield
    units: float = _D["units"]          # per unit (board presence beyond raw stats)
    hand: float = _D["hand"]            # per card in hand, capped at HAND_CAP
    frontline: float = _D["frontline"]  # holding the frontline
    lethal: float = _D["lethal"]        # my on-board attack >= their HQ health
    # resources = hand (up to the 9-card limit) + units; deck = cards left / 10.
    # Both 0 (off) in v1: they did not help under the old rules.
    resources: float = _D["resources"]
    deck: float = _D["deck"]
    unspent: float = 0.4     # per kredit left unused when ending the turn
    scale: float = 12.0      # tanh scale for the [-1, 1] value
    hand_cap: int = 6
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in (*FEATURES, "unspent", "scale")}


def _unit_value(unit: UnitState) -> float:
    static = static_features(unit.card_id)
    value = max(0, unit.attack) + max(0, unit.defense)
    value += static[-1] * 3.0 * 1.5          # heavy armor level (stored /3)
    value += 1.0 * static[_GUARD] + 0.5 * static[_BLITZ]
    if unit.status.get("pinned") or unit.status.get("suppressed"):
        value *= 0.7
    return value


def features(player: PlayerState, enemy: PlayerState, hand_cap: int = 6) -> dict[str, float]:
    attack = sum(max(0, unit.attack) for unit in player.units)
    return {
        "hq": math.sqrt(max(0, player.hq.current_health)),
        "board": sum(_unit_value(unit) for unit in player.units),
        "units": float(len(player.units)),
        "hand": float(min(len(player.hand), hand_cap)),
        "frontline": float(any(unit.position == "frontline" for unit in player.units)),
        "lethal": float(attack >= max(1, enemy.hq.current_health)),
        "resources": float(min(len(player.hand), 9) + len(player.units)),
        "deck": len(player.deck) / 10.0,
    }


def evaluate(state: GameState, player_id: str, weights: HeuristicWeights | None = None) -> float:
    """Value in [-1, 1] from ``player_id``'s point of view."""
    w = weights or HeuristicWeights()
    status = state.game_status.value
    if status != "in_progress":
        if status == "draw": return 0.0
        return 1.0 if (status == "player_one_won") == (player_id == "p1") else -1.0
    enemy_id = "p2" if player_id == "p1" else "p1"
    me, them = state.players[player_id], state.players[enemy_id]
    mine, theirs = features(me, them, w.hand_cap), features(them, me, w.hand_cap)
    score = sum(getattr(w, name) * (mine[name] - theirs[name]) for name in FEATURES)
    return math.tanh(score / w.scale)


def action_scores(state: GameState, player_id: str, legal_actions: Sequence[Action], cards: CardDatabase,
                  weights: HeuristicWeights | None = None) -> list[float]:
    """Board score after each legal action (-inf if the engine rejects it).
    Ending the turn is scored on the current board minus the unspent-kredit
    penalty."""
    w = weights or HeuristicWeights(); scores = []
    for action in legal_actions:
        if isinstance(action, PassAction):
            kredits = state.players[player_id].resources.kredits
            scores.append(evaluate(state, player_id, w) - math.tanh(w.unspent * kredits / w.scale)); continue
        clone = state.clone_for_search()
        try:
            Simulator(cards, state=clone).step_fast(action)
        except Exception:  # an engine error on one branch must not lose the game
            scores.append(-math.inf); continue
        scores.append(evaluate(clone, player_id, w))
    return scores


class GreedyHeuristicAgent(BaseAgent):
    """One-step lookahead: play the action whose resulting board scores best.

    Ending the turn is scored on the current board minus a penalty for each
    unspent kredit, so the agent keeps acting while that improves its board.
    """
    def __init__(self, weights: HeuristicWeights | None = None, *, epsilon: float = 0.0, temperature: float = 0.05, seed: int = 0) -> None:
        # epsilon: chance of a uniformly random legal action (diverse bootstrap
        # games). temperature: softmax temperature of ``last_policy``, which
        # SelfPlayRunner stores as the policy target when imitating this agent.
        self.weights = weights or HeuristicWeights(); self.state = None; self.player_id = None; self.cards = None
        self.epsilon, self.temperature = epsilon, temperature
        import random
        self.rng = random.Random(seed)

    def set_state(self, state, player_id: str, cards: CardDatabase | None = None) -> None:
        self.state, self.player_id, self.cards = state, player_id, cards

    def select_action(self, observation: dict, legal_actions: Sequence[Action]) -> Action:
        if self.state is None or self.cards is None:
            raise RuntimeError("GreedyHeuristicAgent needs set_state(state, player_id, cards)")
        scores = action_scores(self.state, self.player_id, legal_actions, self.cards, self.weights)
        best_index = max(range(len(scores)), key=scores.__getitem__)
        best = legal_actions[best_index] if scores[best_index] != -math.inf else None
        best = best if best is not None else legal_actions[0]
        finite = [x for x in scores if x != -math.inf]
        top = max(finite) if finite else 0.0
        weights = [math.exp((x - top) / self.temperature) if x != -math.inf else 0.0 for x in scores]
        total = sum(weights) or 1.0
        self.last_policy = [x / total for x in weights]
        if self.epsilon and self.rng.random() < self.epsilon:
            return self.rng.choice(list(legal_actions))
        return best
