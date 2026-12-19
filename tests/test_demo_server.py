"""Smoke tests for the replay/analysis demo (tools/demo/server.py)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _server():
    spec = importlib.util.spec_from_file_location("demo_server", ROOT / "tools/demo/server.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_every_catalogue_card_has_a_chinese_name():
    catalogue = json.loads((ROOT / "data/source/kards_info_cards.json").read_text(encoding="utf-8"))["cards"]
    names = json.loads((ROOT / "data/source/card_names_zh.json").read_text(encoding="utf-8"))["cards"]
    assert {card["id"] for card in catalogue} <= set(names)
    assert names["panzer_ivg"]["zh"] == "四號坦克 G 型"


def test_play_rewind_and_reload_a_game():
    server = _server()
    app = server.App(model_path=None)
    assert "net_mcts" not in app.handle("/api/meta", {})["ais"]
    view = app.handle("/api/new", {"p1": "日澳快攻", "p2": "德意直空", "seed": 7})
    assert view["step"] == 0 and view["legal"]
    for _ in range(4):
        view = app.handle("/api/ai_step", {"ai": "greedy", "until_turn_end": True})
    analysis = app.handle("/api/analyse", {"ai": "heuristic_mcts", "simulations": 16})
    assert analysis["best"] is not None and abs(sum(r.get("visits", 0) for r in analysis["rows"]) - 1) < 1e-6
    record = app.handle("/api/record", {})
    rewound = app.handle("/api/goto", {"step": 2})
    assert rewound["step"] == 2 and len(rewound["history"]) == 2
    reloaded = app.handle("/api/load", {"record": record})
    assert reloaded["step"] == view["step"]
    assert reloaded["players"]["p1"]["hq"] == view["players"]["p1"]["hq"]


def test_free_play_edits_are_steps_that_replay():
    server = _server()
    app = server.App(model_path=None)
    app.handle("/api/new", {"p1": "日澳快攻", "p2": "德意直空", "seed": 7})
    view = app.handle("/api/edit", {"op": {"kind": "clear", "player": "p2"}})
    assert view["players"]["p2"]["hand_count"] == 0
    app.handle("/api/ai_step", {"ai": "greedy", "until_turn_end": True})          # P1's turn
    cards = app.handle("/api/cards", {"player": "p2", "scope": "deck"})["cards"]
    pick = next(c for c in cards if c["kredits"] is not None and c["kredits"] <= 2 and c["attack"] is not None)
    app.handle("/api/edit", {"op": {"kind": "add", "player": "p2", "card_id": pick["id"]}})
    view = app.handle("/api/edit", {"op": {"kind": "kredits", "player": "p2", "value": 5}})
    play = next(a for a in view["legal"] if a["kind"] == "play" and pick["zh"] in a["text"])
    view = app.handle("/api/play", {"index": play["index"]})
    assert any(u["id"].startswith(pick["id"]) for u in view["players"]["p2"]["units"])
    assert len(app.handle("/api/cards", {"player": "p2", "scope": "nation"})["cards"]) > len(cards)
    record = app.handle("/api/record", {})
    assert any("op" in step for step in record["steps"])
    reloaded = app.handle("/api/load", {"record": record})
    assert reloaded["step"] == view["step"] and reloaded["players"]["p2"]["units"] == view["players"]["p2"]["units"]


def test_pimc_analysis_ignores_the_opponents_actual_hand():
    """With worlds > 0 the AI knows only the opponent's hand size."""
    server = _server()

    def analysis_with_p2_card(card_id):
        app = server.App(model_path=None)
        app.handle("/api/new", {"p1": "日澳快攻", "p2": "德意直空", "seed": 7})
        app.handle("/api/edit", {"op": {"kind": "clear", "player": "p2"}})
        app.handle("/api/edit", {"op": {"kind": "add", "player": "p2", "card_id": card_id}})
        return app.handle("/api/analyse", {"ai": "heuristic_mcts", "simulations": 16, "worlds": 3})

    cards = server.Session(server.Catalog(), ("日澳快攻", "德意直空"), 7).cards_for("p2", "deck")
    first, second = cards[0]["id"], cards[-1]["id"]
    a, b = analysis_with_p2_card(first), analysis_with_p2_card(second)
    assert a["summary"]["worlds"] == 3
    assert [(r["index"], r["visits"]) for r in a["rows"]] == [(r["index"], r["visits"]) for r in b["rows"]]


def test_unknown_opponent_by_nation_moving_first_with_face_down_hand():
    server = _server()
    app = server.App(model_path=None)
    view = app.handle("/api/new", {"ours": "日澳快攻", "opp": {"main": "Germany", "ally": "Italy"}, "first": "opp",
                                   "seed": 4, "hide": "p1"})
    assert view["ours"] == "p2" and view["opp"] == "p1" and view["current"] == "p1"
    opp = view["players"]["p1"]
    assert opp["hand"] == [] and opp["hand_count"] > 0 and "未知牌組" in opp["label"]
    cards = app.handle("/api/cards", {"player": "p1", "scope": "nation"})["cards"]
    assert {c["nation"] for c in cards} == {"德國", "義大利"}
    pick = next(c for c in cards if c["kredits"] == 1 and c["attack"] is not None)
    before = opp["hand_count"]
    view = app.handle("/api/edit", {"op": {"kind": "reveal", "player": "p1", "card_id": pick["id"]}, "hide": "p1"})
    assert view["players"]["p1"]["hand_count"] == before            # revealed, not added
    play = next(a for a in view["legal"] if a.get("card") == pick["id"])
    view = app.handle("/api/play", {"index": play["index"], "hide": "p1"})
    assert view["players"]["p1"]["hand_count"] == before - 1
    record = app.handle("/api/record", {})
    reloaded = app.handle("/api/load", {"record": record, "hide": "p1"})
    assert reloaded["ours"] == "p2" and reloaded["players"]["p1"]["units"] == view["players"]["p1"]["units"]


def test_our_hand_can_be_set_to_the_real_cards_and_units_show_operation_cost():
    server = _server()
    app = server.App(model_path=None)
    app.handle("/api/new", {"ours": "德芬車", "opp": {"main": "Britain", "ally": "Anzac"}, "first": "ours", "seed": 1})
    view = app.handle("/api/edit", {"op": {"kind": "clear", "player": "p1"}})
    assert view["players"]["p1"]["hand_count"] == 0
    view = app.handle("/api/edit", {"op": {"kind": "add", "player": "p1", "card_id": "sd_kfz_10_pak_38"}})
    assert [c["id"] for c in view["players"]["p1"]["hand"]] == ["sd_kfz_10_pak_38"]
    assert view["players"]["p1"]["hand"][0]["cost"] == 1 and view["players"]["p1"]["hand"][0]["operation"] == 1
    play = next(a for a in view["legal"] if a.get("card") == "sd_kfz_10_pak_38")
    view = app.handle("/api/play", {"index": play["index"]})
    assert view["players"]["p1"]["units"][0]["op"] == 1


def test_unknown_ally_is_set_by_the_first_ally_card_and_survives_rewind_and_reload():
    server = _server()
    app = server.App(model_path=None)
    view = app.handle("/api/new", {"ours": "德芬車", "opp": {"main": "Japan", "ally": None}, "first": "opp", "seed": 3, "hide": "p1"})
    opp = view["players"]["p1"]
    assert opp["ally_open"] and opp["ally"] is None and "盟國未知" in opp["label"]
    # every nation that can be an ally is offered until one is seen
    nations = {c["nation"] for c in app.handle("/api/cards", {"player": "p1", "scope": "nation"})["cards"]}
    assert {"日本", "澳紐", "美國", "義大利"} <= nations
    cards = app.handle("/api/cards", {"player": "p1", "scope": "nation"})["cards"]
    anzac = next(c for c in cards if c["nation"] == "澳紐" and c["kredits"] is not None)
    before = opp["hand_count"]
    view = app.handle("/api/edit", {"op": {"kind": "reveal", "player": "p1", "card_id": anzac["id"]}, "hide": "p1"})
    opp = view["players"]["p1"]
    assert not opp["ally_open"] and opp["ally"] == "澳紐" and "日本＋澳紐" in opp["label"]
    assert opp["hand_count"] == before and "盟國設為澳紐" in view["history"][-1]["action"]
    state = app.session.env.state.players["p1"]
    ally_cards = [c for c in state.deck + state.hand if app.catalog.cards.get(c).nation == "Anzac"]
    assert 2 <= len(ally_cards) <= 12
    # now only Japan + Anzac; a third nation is refused
    nations = {c["nation"] for c in app.handle("/api/cards", {"player": "p1", "scope": "nation"})["cards"]}
    assert nations == {"日本", "澳紐"}
    usa = next(c for c in cards if c["nation"] == "美國")
    try:
        app.handle("/api/edit", {"op": {"kind": "reveal", "player": "p1", "card_id": usa["id"]}})
        raise AssertionError("a third nation must be refused")
    except ValueError as exc:
        assert "日本＋澳紐" in str(exc)
    # the record replays to the same state; rewinding forgets the ally again
    record = app.handle("/api/record", {})
    reloaded = app.handle("/api/load", {"record": record, "hide": "p1"})
    assert reloaded["players"]["p1"]["ally"] == "澳紐"
    assert sorted(app.session.env.state.players["p1"].deck) == sorted(state.deck)
    view = app.handle("/api/goto", {"step": 0, "hide": "p1"})
    assert view["players"]["p1"]["ally_open"]
