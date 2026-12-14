"""KARDS: ground units in the support line may attack enemy units in the
frontline, but not the enemy support line or HQ (2026-12-14 fix; reported from
the demo: Sd Kfz 10 PaK 38 could not attack a DINGO holding the frontline)."""
import unittest
from pathlib import Path

from simulator.actions.action import AttackAction
from simulator.cards.loader import CardDatabase
from simulator.core.state import GameState, PlayerState, ResourceState, UnitState

CATALOG = Path(__file__).resolve().parents[1] / "data/source/kards_info_cards.json"


class SupportLineAttackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = CardDatabase.from_file(CATALOG)

    def _state(self) -> GameState:
        state = GameState(current_player="p1", players={
            "p1": PlayerState("p1", "Germany", resources=ResourceState(5, 5),
                              units=[UnitState("pak", "sd_kfz_10_pak_38", 1, 3, "p1", "support_line")]),
            "p2": PlayerState("p2", "Britain", ally_nation="Anzac", resources=ResourceState(5, 5),
                              units=[UnitState("dingo", "dingo", 0, 1, "p2", "frontline"),
                                     UnitState("back", "dingo", 0, 1, "p2", "support_line")]),
        }, graveyard={"p1": [], "p2": []})
        state.battlefield = {"frontline": ["dingo"], "support_line": ["pak", "back"]}
        return state

    def test_support_line_tank_can_attack_enemy_frontline_unit(self) -> None:
        state = self._state()
        AttackAction("p1", "pak", "dingo").validate(state, self.cards)
        AttackAction("p1", "pak", "dingo").execute(state, self.cards)
        self.assertNotIn("dingo", [u.instance_id for u in state.players["p2"].units])

    def test_support_line_tank_cannot_reach_support_line_or_hq(self) -> None:
        state = self._state()
        for target in ("back", None):
            with self.assertRaises(Exception):
                AttackAction("p1", "pak", target).validate(state, self.cards)


if __name__ == "__main__":
    unittest.main()
