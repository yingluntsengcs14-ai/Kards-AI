"""KARDS AI 復盤／分析介面（期末成果展示用）。

在瀏覽器裡操作一局 KARDS 對局：
* 任一方都可以由人手動選動作（模擬「對手如果這樣出」），或交給 AI。
* 「AI 建議」會針對目前輪到的一方跑搜尋，列出每個合法動作的
  搜尋次數佔比、預估勝率、網路先驗與人工盤面評分，說明 AI 為什麼這樣出。
* 時間軸上每一步都可以點回去，從那一步改走別的動作（分支復盤）。
* 對局紀錄可以存成 JSON，之後再載入重看。

卡牌名稱用 kards.com 官方繁體中文（data/source/card_names_zh.json）。

執行（在 repo 根目錄）::

    python tools/demo/server.py --model runs/champion.pt

然後瀏覽器開 http://127.0.0.1:8770 。沒有 --model 時只能用不需要網路的 AI
（人工評分 MCTS、貪婪 AI、rule）。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai.agents import RuleBasedAgent  # noqa: E402
from ai.heuristic import action_scores, evaluate as heuristic_value  # noqa: E402
from simulator.actions.action import (  # noqa: E402
    AttackAction, MoveUnitAction, MulliganAction, PassAction, PlayCardAction, UseAbilityAction,
    _operation_cost, card_play_cost,
)
from simulator.cards.deck_code import Deck, load_meta_decks  # noqa: E402
from simulator.cards.loader import CardDatabase  # noqa: E402
from simulator.core.game import Simulator  # noqa: E402

CARDS_PATH = ROOT / "data/source/kards_info_cards.json"
NAMES_PATH = ROOT / "data/source/card_names_zh.json"
PAGE = Path(__file__).with_name("index.html")

NATION_ZH = {"Britain": "英國", "Germany": "德國", "Soviet": "蘇聯", "USA": "美國", "Japan": "日本",
             "France": "法國", "Italy": "義大利", "Poland": "波蘭", "Finland": "芬蘭", "Anzac": "澳紐",
             "ANZAC": "澳紐", "Neutral": "中立"}
TYPE_ZH = {"infantry": "步兵", "tank": "坦克", "artillery": "火砲", "fighter": "戰鬥機", "bomber": "轟炸機",
           "order": "指令", "countermeasure": "反制"}
OPTION_ZH = {"sunny": "晴天", "rain": "雨天", "storm": "暴風雨"}
POSITION_ZH = {"frontline": "前線", "support_line": "支援線"}

AI_KINDS = {
    "heuristic_mcts": "人工評分 MCTS",
    "net_mcts": "網路＋人工評分 MCTS",
    "net": "網路直接出牌（不搜尋）",
    "greedy": "貪婪 AI（往前看一步）",
    "rule": "規則型 AI",
}


class Catalog:
    def __init__(self) -> None:
        self.cards = CardDatabase.from_file(CARDS_PATH)
        names = json.loads(NAMES_PATH.read_text(encoding="utf-8"))["cards"] if NAMES_PATH.exists() else {}
        self.names = names

    def zh(self, card_id: str | None) -> str:
        if not card_id:
            return "?"
        entry = self.names.get(card_id)
        if entry:
            return entry["zh"]
        return self.cards.get(card_id).name if card_id in self.cards else card_id

    def info(self, card_id: str) -> dict:
        card = self.cards.get(card_id) if card_id in self.cards else None
        entry = self.names.get(card_id, {})
        return {
            "id": card_id, "zh": self.zh(card_id), "en": entry.get("en") or (card.name if card else card_id),
            "text": entry.get("text_zh") or (card.text if card else ""),
            "type": TYPE_ZH.get(card.type, card.type) if card else "", "kredits": card.kredits if card else None,
            "attack": card.attack if card else None, "defense": card.defense if card else None,
            "operation": (card.operationCost or 0) if card and card.type not in ("order", "countermeasure") else None,
            "nation": NATION_ZH.get(card.nation, card.nation) if card else "",
        }


# ── one game session with a snapshot per step (for rewinding) ─────────────
MAIN_NATIONS = ("Germany", "Britain", "Soviet", "USA", "Japan")
ALLY_NATIONS = ("France", "Italy", "Poland", "Finland", "Anzac", "Germany", "Britain", "Soviet", "USA", "Japan")
COPY_LIMIT = {"Standard": 4, "Limited": 3, "Special": 2, "Elite": 1}


def collectible(catalog: "Catalog", nation: str) -> list:
    return [c for c in catalog.cards if c.nation == nation and not c.reserved and not c.is_token
            and not c.spawnable and c.set != "OnlySpawnable"]


def nation_deck(catalog: "Catalog", main: str, ally: str | None, seed: int, size: int = 39, ally_max: int = 12) -> Deck:
    """A stand-in deck for an opponent whose list we do not know: random
    collectible cards of its two nations under the copy limits. It only feeds
    the engine (draws) and PIMC's guesses; what the opponent actually plays is
    entered by hand (free play)."""
    import random
    rng = random.Random(seed)
    cards: list[str] = []
    def fill(pool, count):
        bag = [c.id for c in pool for _ in range(min(2, COPY_LIMIT.get(c.rarity, 1)))]
        rng.shuffle(bag); cards.extend(bag[:count])
    if ally and ally != main:
        fill(collectible(catalog, ally), ally_max)
    fill(collectible(catalog, main), size - len(cards))
    name = f"{NATION_ZH.get(main, main)}＋{NATION_ZH.get(ally, ally) if ally else '盟國未知'}{STAND_IN}"
    return Deck(name=name, main_nation=main, ally_nation=ally, cards=tuple(cards))


STAND_IN = "（未知牌組）"   # name suffix of a nation_deck stand-in


def adopt_ally(catalog: "Catalog", player, ally: str, rng, deck_size: int = 39, ally_max: int = 12) -> int:
    """The opponent's ally only shows when it plays an ally card. Set it and
    swap part of the stand-in deck's remaining main-nation cards for random
    ally cards (the same share a real deck has: up to 12 of 39, one of them
    is the card just played). Returns how many cards were swapped."""
    want = min(ally_max - 1, round(len(player.deck) * ally_max / deck_size))
    slots = [i for i, card_id in enumerate(player.deck)
             if card_id in catalog.cards and catalog.cards.get(card_id).nation == player.nation]
    bag = [c.id for c in collectible(catalog, ally) for _ in range(min(2, COPY_LIMIT.get(c.rarity, 1)))]
    rng.shuffle(slots); rng.shuffle(bag)
    count = min(want, len(slots), len(bag))
    for slot, card_id in zip(slots[:count], bag[:count]):
        player.deck[slot] = card_id
    player.ally_nation = ally
    return count


def deck_spec(deck: Deck) -> dict:
    return {"name": deck.name, "main": deck.main_nation, "ally": deck.ally_nation, "cards": list(deck.cards)}


class Session:
    def __init__(self, catalog: Catalog, decks: tuple, seed: int, ours: str = "p1") -> None:
        """decks: (p1 deck, p2 deck), each a meta-deck name or a Deck.
        ours: the seat of 我方 (p1 moves first)."""
        self.catalog = catalog
        meta = {deck.name: deck for deck in load_meta_decks(catalog.cards)}
        self.decks = tuple(meta[d] if isinstance(d, str) else d for d in decks)
        self.seed = seed
        self.ours = ours
        env = Simulator(catalog.cards, record_replay=False)
        env.reset(self.decks[0].cards, self.decks[1].cards,
                  nations=(self.decks[0].main_nation, self.decks[1].main_nation),
                  ally_nations=(self.decks[0].ally_nation, self.decks[1].ally_nation), seed=seed)
        self.env = env
        self.snapshots = [env.state.clone()]   # state before step i
        self.history: list[dict] = []          # step i: who, action text, legal index, effects

    def side(self, pid: str) -> str:
        return "我方" if pid == self.ours else "對手"

    def deck_name(self, pid: str) -> str:
        deck = self.decks[0 if pid == "p1" else 1]
        player = self.env.state.players[pid]
        if deck.name.endswith(STAND_IN):   # the ally may have been learned since
            ally = player.ally_nation
            return f"{NATION_ZH.get(player.nation, player.nation)}＋{NATION_ZH.get(ally, ally) if ally else '盟國未知'}{STAND_IN}"
        return deck.name

    def ally_open(self, pid: str) -> bool:
        """A stand-in deck whose ally is not known yet."""
        deck = self.decks[0 if pid == "p1" else 1]
        return deck.name.endswith(STAND_IN) and self.env.state.players[pid].ally_nation is None

    def label(self, pid: str) -> str:
        return f"{self.side(pid)}（{self.deck_name(pid)}）"

    def _check_nation(self, pid: str, card_id: str) -> str:
        """A card entered for a side must fit its nations. If the side's ally
        is still unknown, an ally card sets it. Returns a note for the timeline."""
        player = self.env.state.players[pid]
        nation = self.catalog.cards.get(card_id).nation
        if nation in (None, "Neutral", player.nation, player.ally_nation):
            return ""
        if self.ally_open(pid) and nation in ALLY_NATIONS:
            import random
            swapped = adopt_ally(self.catalog, player, nation, random.Random(self.seed * 104729 + len(self.history)))
            return f"（盟國設為{NATION_ZH.get(nation, nation)}，牌庫換入 {swapped} 張盟國卡）"
        allowed = "＋".join(NATION_ZH.get(n, n) for n in (player.nation, player.ally_nation) if n)
        raise ValueError(f"「{self.catalog.zh(card_id)}」是{NATION_ZH.get(nation, nation)}的卡，{self.side(pid)}是{allowed}")

    # unit / action naming
    def _unit(self, state, unit_id: str | None) -> str:
        if unit_id is None:
            return "總部"
        for player in state.players.values():
            for unit in player.units:
                if unit.instance_id == unit_id:
                    side = self.side(unit.owner_id)
                    return f"{side} {self.catalog.zh(unit.card_id)}（{unit.attack}/{unit.defense}）"
        return unit_id

    def describe(self, state, action) -> str:
        z = self.catalog.zh
        if isinstance(action, PlayCardAction):
            text = f"打出「{z(action.card_id)}」"
            card = self.catalog.cards.get(action.card_id) if action.card_id in self.catalog.cards else None
            if card is not None and card.type not in ("order", "countermeasure"):
                text += f" 到{POSITION_ZH.get(action.position, action.position)}"
            if action.target_unit_id:
                text += f"，目標：{self._unit(state, action.target_unit_id)}"
            if action.selected_card_id:
                text += f"，選擇：{z(action.selected_card_id)}"
            if action.selected_option:
                text += f"，選項：{OPTION_ZH.get(action.selected_option, action.selected_option)}"
            return text
        if isinstance(action, AttackAction):
            target = "敵方總部" if action.target_unit_id is None else self._unit(state, action.target_unit_id)
            return f"{self._unit(state, action.attacker_id)} 攻擊 {target}"
        if isinstance(action, MoveUnitAction):
            return f"{self._unit(state, action.unit_id)} 移動"
        if isinstance(action, UseAbilityAction):
            return f"{self._unit(state, action.unit_id)} 使用能力"
        if isinstance(action, MulliganAction):
            return "換牌"
        if isinstance(action, PassAction):
            return "結束回合"
        return type(action).__name__

    @staticmethod
    def refs(state, action) -> dict:
        """What an action touches, so the page can highlight it on the board:
        src = acting unit id, card = hand card id, tgt = unit id or 'hq:<pid>'."""
        mover = state.current_player; enemy = "p2" if mover == "p1" else "p1"
        if isinstance(action, PlayCardAction):
            return {"card": action.card_id, "tgt": action.target_unit_id}
        if isinstance(action, AttackAction):
            return {"src": action.attacker_id, "tgt": action.target_unit_id or f"hq:{enemy}"}
        if isinstance(action, (MoveUnitAction, UseAbilityAction)):
            return {"src": action.unit_id}
        return {}

    @staticmethod
    def kind(action) -> str:
        return {PlayCardAction: "play", AttackAction: "attack", MoveUnitAction: "move",
                UseAbilityAction: "ability", PassAction: "pass"}.get(type(action), "other")

    def legal(self):
        return self.env.get_available_actions()

    def _effects(self, before, after) -> list[str]:
        lines = []
        for pid in ("p1", "p2"):
            b, a = before.players[pid], after.players[pid]
            if a.hq.current_health != b.hq.current_health:
                delta = a.hq.current_health - b.hq.current_health
                lines.append(f"{self.label(pid)} 總部 {'+' if delta > 0 else ''}{delta}（剩 {a.hq.current_health}）")
            old = {u.instance_id: u for u in b.units}; new = {u.instance_id: u for u in a.units}
            for uid, unit in old.items():
                if uid not in new:
                    lines.append(f"{self.label(pid)} 的 {self.catalog.zh(unit.card_id)} 被摧毀")
                elif (new[uid].attack, new[uid].defense) != (unit.attack, unit.defense):
                    lines.append(f"{self.catalog.zh(unit.card_id)}：{unit.attack}/{unit.defense} → {new[uid].attack}/{new[uid].defense}")
                elif new[uid].position != unit.position:
                    lines.append(f"{self.catalog.zh(unit.card_id)} 移到{POSITION_ZH.get(new[uid].position, new[uid].position)}")
            for uid, unit in new.items():
                if uid not in old:
                    lines.append(f"{self.label(pid)} 部署 {self.catalog.zh(unit.card_id)}（{unit.attack}/{unit.defense}）")
            if len(a.hand) > len(b.hand) and before.current_player == after.current_player:
                lines.append(f"{self.label(pid)} 手牌 +{len(a.hand) - len(b.hand)}")
        if after.current_player != before.current_player:
            lines.append(f"輪到 {self.label(after.current_player)}，第 {after.turn_number} 回合")
        return lines

    def play(self, index: int, by: str = "手動") -> dict:
        legal = self.legal()
        if not 0 <= index < len(legal):
            raise ValueError("動作編號超出範圍")
        action = legal[index]
        before = self.env.state.clone(); pid = before.current_player
        text = self.describe(before, action)
        self.env.step_fast(action)
        self.history.append({"player": pid, "label": self.label(pid), "action": text, "index": index, "by": by,
                             "turn": before.turn_number, "effects": self._effects(before, self.env.state)})
        self.snapshots.append(self.env.state.clone())
        return self.history[-1]

    def goto(self, step: int) -> None:
        if not 0 <= step < len(self.snapshots):
            raise ValueError("步數超出範圍")
        self.snapshots = self.snapshots[: step + 1]; self.history = self.history[:step]
        self.env = Simulator(self.catalog.cards, state=self.snapshots[-1].clone(), record_replay=False)

    # ── free play: edit a side's hand / kredits (simulate any opponent move) ──
    def edit(self, op: dict, by: str = "自由編輯") -> dict:
        """Apply a hand/kredit edit as its own timeline step.

        ``add``: put a card into ``player``'s hand (one copy is taken out of
        the deck when the deck holds it, so the deck stays consistent).
        ``remove``: take the hand card at ``slot`` back to the bottom of the deck.
        ``clear``: return the whole hand to the deck.
        ``kredits``: set current kredits (0..max 12).
        """
        state = self.env.state; pid = op["player"]; player = state.players[pid]
        kind = op["kind"]; z = self.catalog.zh
        if kind == "add":
            card_id = op["card_id"]
            if card_id not in self.catalog.cards:
                raise ValueError(f"沒有這張卡：{card_id}")
            ally_note = self._check_nation(pid, card_id)
            if card_id in player.deck:
                player.deck.remove(card_id)
            player.hand.append(card_id); text = f"【手牌調整】{self.label(pid)} 手牌加入「{z(card_id)}」{ally_note}"
        elif kind == "reveal":
            # The opponent plays a card we only now see: it was one of its
            # face-down hand cards. Swap it in for an unseen card (that card
            # goes back into the deck), so the hand COUNT stays what the real
            # game shows.
            import random
            card_id = op["card_id"]
            if card_id not in self.catalog.cards:
                raise ValueError(f"沒有這張卡：{card_id}")
            ally_note = self._check_nation(pid, card_id)
            if card_id in player.hand:
                note = "（本來就在手牌）"
            elif player.hand:
                rng = random.Random(self.seed * 7919 + len(self.history))
                slot = rng.randrange(len(player.hand)); old = player.hand[slot]
                player.hand[slot] = card_id
                if card_id in player.deck:
                    player.deck.remove(card_id)
                player.deck.insert(rng.randrange(len(player.deck) + 1), old)
                note = ""
            else:
                if card_id in player.deck:
                    player.deck.remove(card_id)
                player.hand.append(card_id); note = "（手牌原本是空的，多加一張）"
            text = f"【對手出牌】{self.label(pid)} 亮出「{z(card_id)}」{note}{ally_note}"
        elif kind == "remove":
            card_id = player.hand.pop(int(op["slot"])); player.deck.append(card_id)
            text = f"【手牌調整】{self.label(pid)} 手牌移除「{z(card_id)}」"
        elif kind == "clear":
            player.deck.extend(player.hand); count = len(player.hand); player.hand.clear()
            text = f"【手牌調整】{self.label(pid)} 清空手牌（{count} 張放回牌庫）"
        elif kind == "kredits":
            value = max(0, min(12, int(op["value"])))
            player.resources.kredits = value
            player.resources.max_kredits = max(player.resources.max_kredits, value)
            text = f"【手牌調整】{self.label(pid)} 指揮點設為 {value}"
        else:
            raise ValueError(f"未知的編輯：{kind}")
        self.env._action_cache = None
        self.history.append({"player": pid, "label": self.label(pid), "action": text, "index": None, "op": op,
                             "by": by, "turn": state.turn_number, "effects": []})
        self.snapshots.append(self.env.state.clone())
        return self.history[-1]

    def apply(self, entry: dict) -> None:
        if entry.get("op"):
            self.edit(entry["op"], entry.get("by", "自由編輯"))
        else:
            self.play(int(entry["index"]), entry.get("by", "手動"))

    def cards_for(self, pid: str, scope: str) -> list[dict]:
        """Cards a side could plausibly hold: its deck list, or its two nations."""
        deck = self.decks[0 if pid == "p1" else 1]
        left = self.env.state.players[pid].deck
        if scope == "deck":
            ids = sorted(set(deck.cards))
        else:
            player = self.env.state.players[pid]
            # an unknown ally: offer every nation that can be one
            nations = {player.nation, *ALLY_NATIONS} if self.ally_open(pid) else {player.nation, player.ally_nation}
            ids = sorted(c.id for c in self.catalog.cards if c.nation in nations and not getattr(c, "is_token", False)
                         and c.set not in ("OnlySpawnable",) and not c.reserved)
        rows = [{**self.catalog.info(card_id), "in_deck": left.count(card_id), "in_list": deck.cards.count(card_id)} for card_id in ids]
        return sorted(rows, key=lambda r: (r["kredits"] if r["kredits"] is not None else 99, r["zh"]))

    def record(self) -> dict:
        steps = [{"op": h["op"], "by": h["by"]} if h.get("op") else {"index": h["index"], "by": h["by"]} for h in self.history]
        return {"decks": [d.name for d in self.decks], "deck_specs": [deck_spec(d) for d in self.decks],
                "ours": self.ours, "seed": self.seed, "steps": steps}

    def _op_cost(self, unit) -> int | None:
        """Kredits this unit pays to move or attack right now (modifiers included)."""
        try:
            return _operation_cost(unit, self.catalog.cards.get(unit.card_id))
        except Exception:
            return None

    def _hand_card(self, state, pid: str, card_id: str) -> dict:
        info = self.catalog.info(card_id)
        try:
            info["cost"] = card_play_cost(state, pid, self.catalog.cards.get(card_id), self.catalog.cards)
        except Exception:
            info["cost"] = info["kredits"]
        return info

    def view(self, hide_hand: str | None = None) -> dict:
        state = self.env.state
        players = {}
        for pid, player in state.players.items():
            deck = self.decks[0 if pid == "p1" else 1]
            units = [{**self.catalog.info(u.card_id), "id": u.instance_id, "card_id": u.card_id, "atk": u.attack, "def": u.defense,
                      "op": self._op_cost(u),
                      "position": u.position, "status": {k: v for k, v in u.status.items() if isinstance(v, (bool, int, str)) and v}}
                     for u in player.units]
            players[pid] = {
                "label": self.label(pid), "deck": self.deck_name(pid),
                "nation": NATION_ZH.get(player.nation, player.nation), "ally": NATION_ZH.get(player.ally_nation, player.ally_nation),
                "ally_open": self.ally_open(pid),
                "hq": player.hq.current_health, "hq_max": player.hq.max_health,
                "kredits": player.resources.kredits, "max_kredits": player.resources.max_kredits,
                "deck_left": len(player.deck), "hand_count": len(player.hand),
                "hand": [] if hide_hand == pid else [self._hand_card(state, pid, card_id) for card_id in player.hand],
                "units": units,
                "countermeasures": len(player.active_countermeasures),
                "heuristic": round(heuristic_value(state, pid), 3),
            }
        legal = self.legal() if not self.env.is_terminal() else []
        status = state.game_status.value
        outcome = {"player_one_won": f"{self.label('p1')} 獲勝", "player_two_won": f"{self.label('p2')} 獲勝",
                   "draw": "平手"}.get(status)
        return {
            "turn": state.turn_number, "current": state.current_player, "status": status, "outcome": outcome,
            "players": players,
            "legal": [{"index": i, "text": self.describe(state, a), "kind": self.kind(a), **self.refs(state, a)} for i, a in enumerate(legal)],
            "history": self.history, "step": len(self.history), "seed": self.seed, "ours": self.ours,
            "opp": "p2" if self.ours == "p1" else "p1",
        }


# ── AIs: choose an action and/or explain the choice ───────────────────────
class Brains:
    def __init__(self, catalog: Catalog, model_path: str | None) -> None:
        self.catalog = catalog
        from ai.observation import ObservationEncoder
        self.encoder = ObservationEncoder(catalog.cards)
        self.model = None
        if model_path and Path(model_path).exists():
            from ai.network import KARDSNet
            self.model = KARDSNet.load_checkpoint(model_path, device="cpu"); self.model.eval()
        self.model_path = model_path

    def available(self) -> dict:
        return {k: v for k, v in AI_KINDS.items() if self.model is not None or k not in ("net_mcts", "net")}

    def _net(self, state, pid, legal):
        import torch
        from ai.action_encoder import ActionEncoder
        feats, mask = ActionEncoder().encode_legal_actions(legal, pad_to_max=False)
        with torch.no_grad():
            logits, value = self.model(self.encoder.encode(state, pid), feats, mask)
        probs = torch.softmax(logits[0][: len(legal)], dim=0).tolist()
        return probs, float(value.reshape(-1)[0])

    def analyse(self, session: Session, kind: str, simulations: int = 64, worlds: int = 0) -> dict:
        """Per-action explanation for the side to move."""
        state = session.env.state; pid = state.current_player; legal = session.legal()
        if not legal:
            return {"rows": [], "best": None}
        t = time.time()
        heur = action_scores(state, pid, legal, self.catalog.cards)
        rows = [{"index": i, "text": session.describe(state, a), "kind": session.kind(a), **session.refs(state, a),
                 "heuristic": None if h == -math.inf else round(h, 3)} for i, (a, h) in enumerate(zip(legal, heur))]
        summary = {"ai": AI_KINDS.get(kind, kind), "player": session.label(pid)}
        if kind in ("heuristic_mcts", "net_mcts"):
            import random
            from ai.action_encoder import action_key
            from ai.mcts import MCTS
            from ai.pimc import determinize
            model = self.model if kind == "net_mcts" else None
            # worlds == 0: search the real state (sees the opponent's hand and
            # both deck orders). worlds > 0: PIMC -- search that many sampled
            # worlds where the opponent's hand/deck are re-dealt from what this
            # side cannot see, and average; the AI then only knows the opponent's
            # hand SIZE, not its cards.
            rng = random.Random(session.seed * 1000 + len(session.history))
            slot_of = {action_key(a): i for i, a in enumerate(legal)}
            visits = [0.0] * len(legal); qsum = [0.0] * len(legal); qn = [0] * len(legal)
            priors = [0.0] * len(legal); root_values = []; used = 0
            for world_index in range(max(1, worlds)):
                world = determinize(state, pid, self.catalog.cards, rng) if worlds else state
                search = MCTS(model, self.encoder, simulations=simulations, seed=session.seed + len(session.history) + world_index)
                if kind == "net_mcts":
                    search.heuristic_value_weight, search.heuristic_prior_weight = 0.3, 0.5
                else:  # no network: heuristic priors and values (84% vs rule at 32 simulations)
                    search.heuristic_value_weight = 1.0
                _, policy = search.search(world, self.catalog.cards, pid)
                root = search.last_root
                for i, world_action in enumerate(root.actions):
                    slot = slot_of.get(action_key(world_action))
                    if slot is None:
                        continue
                    visits[slot] += policy.get(str(i), 0.0)
                    priors[slot] += root.priors[i] if i < len(root.priors) else 0.0
                    child = root.children.get(i)
                    if child is not None and child.visit_count:
                        q = child.value if child.player_to_move == pid else -child.value
                        qsum[slot] += q; qn[slot] += 1
                if root.visit_count:
                    root_values.append(root.value)
                used += 1
            total = sum(visits) or 1.0
            for i, row in enumerate(rows):
                row["visits"] = visits[i] / total
                row["prior"] = round(priors[i] / used, 3)
                if qn[i]:
                    row["winrate"] = round((qsum[i] / qn[i] + 1) / 2, 3)
            best = max(range(len(rows)), key=lambda i: visits[i])
            summary["winrate"] = round((sum(root_values) / len(root_values) + 1) / 2, 3) if root_values else None
            summary["simulations"] = simulations
            summary["worlds"] = worlds
        elif kind == "net":
            probs, value = self._net(state, pid, legal)
            for row, p in zip(rows, probs):
                row["prior"] = round(p, 3)
            best = max(range(len(rows)), key=lambda i: probs[i])
            summary["winrate"] = round((value + 1) / 2, 3)
        elif kind == "greedy":
            best = max(range(len(rows)), key=lambda i: heur[i])
            summary["winrate"] = round((heuristic_value(state, pid) + 1) / 2, 3)
        else:  # rule
            choice = RuleBasedAgent().select_action({}, legal)
            best = legal.index(choice)
        summary["seconds"] = round(time.time() - t, 2)
        order = sorted(rows, key=lambda r: (-(r.get("visits") or 0), -(r.get("prior") or 0), -(r["heuristic"] if r["heuristic"] is not None else -9)))
        return {"rows": order, "best": best, "summary": summary}


# ── HTTP plumbing ─────────────────────────────────────────────────────────
class App:
    def __init__(self, model_path: str | None) -> None:
        self.catalog = Catalog(); self.brains = Brains(self.catalog, model_path)
        self.lock = threading.Lock(); self.session: Session | None = None

    def handle(self, path: str, body: dict) -> dict:
        with self.lock:
            if path == "/api/meta":
                return {"decks": [{"name": d.name, "nation": NATION_ZH.get(d.main_nation, d.main_nation),
                                   "ally": NATION_ZH.get(d.ally_nation, d.ally_nation)} for d in load_meta_decks(self.catalog.cards)],
                        "ais": self.brains.available(), "model": self.brains.model_path if self.brains.model else None,
                        "names": len(self.catalog.names),
                        "main_nations": [{"id": n, "zh": NATION_ZH[n]} for n in MAIN_NATIONS],
                        "ally_nations": [{"id": n, "zh": NATION_ZH[n]} for n in ALLY_NATIONS]}
            if path == "/api/new":
                seed = int(body.get("seed", 1))
                if "ours" in body:   # 我方 deck + opponent (meta deck or nations) + who moves first
                    ours_deck = body["ours"]
                    opp = body.get("opp") or {}
                    opp_deck = opp["deck"] if opp.get("deck") else nation_deck(self.catalog, opp["main"], opp.get("ally"), seed)
                    first = body.get("first", "ours")
                    decks = (ours_deck, opp_deck) if first == "ours" else (opp_deck, ours_deck)
                    self.session = Session(self.catalog, decks, seed, ours="p1" if first == "ours" else "p2")
                else:
                    self.session = Session(self.catalog, (body["p1"], body["p2"]), seed)
                return self.session.view(body.get("hide"))
            if self.session is None:
                raise ValueError("請先開新局或載入紀錄")
            s = self.session
            if path == "/api/view":
                return s.view(body.get("hide"))
            if path == "/api/play":
                s.play(int(body["index"]), body.get("by", "手動")); return s.view(body.get("hide"))
            if path == "/api/goto":
                s.goto(int(body["step"])); return s.view(body.get("hide"))
            if path == "/api/analyse":
                return self.brains.analyse(s, body.get("ai", "heuristic_mcts"), int(body.get("simulations", 64)), int(body.get("worlds", 0)))
            if path == "/api/ai_step":
                # AI plays for the side to move: one action, or until its turn ends.
                kind = body.get("ai", "heuristic_mcts"); sims = int(body.get("simulations", 32))
                until_turn_end = bool(body.get("until_turn_end")); limit = int(body.get("limit", 1 if not until_turn_end else 60))
                mover = s.env.state.current_player
                for _ in range(limit):
                    if s.env.is_terminal() or s.env.state.current_player != mover:
                        break
                    result = self.brains.analyse(s, kind, sims, int(body.get("worlds", 0)))
                    s.play(result["best"], AI_KINDS.get(kind, kind))
                return s.view(body.get("hide"))
            if path == "/api/record":
                return s.record()
            if path == "/api/load":
                record = body["record"]
                decks = tuple(Deck(name=d["name"], main_nation=d["main"], ally_nation=d["ally"], cards=tuple(d["cards"]))
                              for d in record["deck_specs"]) if record.get("deck_specs") else tuple(record["decks"])
                self.session = Session(self.catalog, decks, int(record["seed"]), ours=record.get("ours", "p1"))
                steps = record.get("steps") or [{"index": i, "by": b} for i, b in zip(record["actions"], record.get("by") or ["手動"] * len(record["actions"]))]
                for entry in steps:
                    self.session.apply(entry)
                return self.session.view(body.get("hide"))
            if path == "/api/edit":
                s.edit(body["op"]); return s.view(body.get("hide"))
            if path == "/api/apply":
                s.apply(body["entry"]); return s.view(body.get("hide"))
            if path == "/api/cards":
                return {"cards": s.cards_for(body["player"], body.get("scope", "deck"))}
            raise ValueError(f"未知的 API：{path}")


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the console quiet
            pass

        def _send(self, code: int, payload: bytes, ctype: str) -> None:
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload))); self.end_headers(); self.wfile.write(payload)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            try:
                result = app.handle(self.path, body); code = 200
            except Exception as error:  # surface engine/AI errors in the page
                result = {"error": f"{type(error).__name__}: {error}"}; code = 400
            self._send(code, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="runs/champion.pt", help="網路 checkpoint（不存在就只用不需要網路的 AI）")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    app = App(str(ROOT / args.model) if not Path(args.model).is_absolute() else args.model)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    url = f"http://127.0.0.1:{args.port}"
    print(f"KARDS AI 復盤介面：{url}（模型：{app.brains.model_path if app.brains.model else '無'}；Ctrl+C 結束）")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
