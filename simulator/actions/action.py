"""Action commands. State is mutated only after each action validates successfully."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import random

from simulator.actions.validator import ActionValidationError, find_unit, opponent_id, require_active_player
from simulator.cards.loader import CardDatabase
from simulator.cards.availability import is_card_available
from simulator.core.state import GameState, UnitState, GameStatus
from simulator.core.turn import TurnManager
from simulator.effects.resolver import EffectContext, EffectResolver
from simulator.rules.battlefield import BattlefieldRules
from simulator.rules.keywords import KeywordEngine
from simulator.rules.abilities import AbilityEngine
from simulator.rules.native import engine_for
from simulator.rules import weather as weather_rules
from simulator.rules import counters
from simulator.countermeasures import CountermeasureResolver
from simulator.rules import intel as intel_rules


class Action(ABC):
    player_id: str

    @abstractmethod
    def validate(self, state: GameState, cards: CardDatabase) -> None:
        """Raise ActionValidationError without changing state if this action is illegal."""

    @abstractmethod
    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        """Apply an already-valid action and return the same state object."""


@dataclass(frozen=True)
class PlayCardAction(Action):
    player_id: str
    card_id: str
    position: str = "support_line"
    target_unit_id: str | None = None
    selected_card_id: str | None = None
    selected_option: str | None = None
    selected_card_zone: str | None = None

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        require_active_player(state, self.player_id)
        player = state.players[self.player_id]
        if self.card_id not in player.hand:
            raise ActionValidationError("Card is not in the player's hand")
        if self.card_id not in cards:
            raise ActionValidationError("Card is absent from the card database")
        if not is_card_available(self.card_id):
            raise ActionValidationError("Card is retired and cannot be played")
        card = cards.get(self.card_id)
        # Enemy "cannot deploy" / "cannot order" aura: check opposing units.
        if card.type in ("infantry", "fighter", "tank", "bomber", "artillery"):
            for enemy_unit in state.players[opponent_id(state, self.player_id)].units:
                if enemy_unit.status.get("enemy_cannot_deploy"):
                    raise ActionValidationError("Enemy unit prevents deploying")
        if card.type == "order":
            for enemy_unit in state.players[opponent_id(state, self.player_id)].units:
                if enemy_unit.status.get("enemy_cannot_order"):
                    raise ActionValidationError("Enemy unit prevents orders")
            # 60th CAVALRY REGIMENT: "Players can only give one order each turn."
            if counters.orders_given_this_turn(state, self.player_id) >= 1 and any(
                    unit.card_id == "60th_cavalry_regiment" for side in state.players.values() for unit in side.units):
                raise ActionValidationError("Only one order each turn (60th CAVALRY REGIMENT)")
        active = any(entry.get("card_id") == card.id for entry in player.active_countermeasures)
        if card.type == "countermeasure" and active:
            # It stays in hand (face up, marked active) until it fires or the
            # game ends -- see CountermeasureResolver.intercept, which is what
            # actually removes it from hand and sends it to the graveyard.
            # Letting a player "replay" it here used to silently succeed as a
            # free activate/deactivate toggle with no net kredit cost, which
            # both breaks the card (a countermeasure should not be cancellable
            # by its own owner for a refund) and, worse, is always a legal
            # action for as long as the card sits in hand -- an agent that
            # prefers playing a card over passing gets stuck toggling it
            # forever and the game never reaches a turn end.
            raise ActionValidationError("Countermeasure is already active")
        rule = engine_for(cards).rule_for(card.id)
        if any(action.kind == "swap_hand_unit_with_friendly" for action in rule.actions):
            if self.selected_card_id is None or self.selected_card_id not in player.hand:
                raise ActionValidationError("This card requires a unit selected from hand")
            selected_card = cards.get(self.selected_card_id) if self.selected_card_id in cards else None
            if selected_card is None or not selected_card.is_unit:
                raise ActionValidationError("Selected hand card must be a unit")
        hand_choice = next((action for action in rule.actions
                            if (action.scope or "").startswith("hand:") and action.kind in
                            {"shuffle_selected_into_deck", "copy_hand_unit_to_support", "convert_hand_card_into_target", "convert_hand_card_into_last_destroyed"}), None)
        if hand_choice is not None:
            from simulator.rules.native import hand_choice_matches
            any_match = any(hand_choice_matches(hand_choice.scope, cards, candidate, player.hand, self.card_id)
                            for candidate in set(player.hand))
            if any_match and not hand_choice_matches(hand_choice.scope, cards, self.selected_card_id, player.hand, self.card_id):
                raise ActionValidationError("This card needs a matching card chosen from hand")
            if not any_match and self.selected_card_id is not None:
                raise ActionValidationError("No card in hand can be chosen")
        described = next((action for action in rule.actions if action.kind == "develop"), None)
        if described is not None:
            from simulator.rules.develop import offers as develop_offers_for, parse_descriptor
            if parse_descriptor(described.card_name or "") is not None:
                offered = develop_offers_for(state, self.player_id, cards, described.card_name or "")
                if offered and self.selected_card_id not in offered:
                    raise ActionValidationError("Choose one of the developed cards")
        develop = next((action for action in rule.actions if action.kind == "develop_from_deck"), None)
        if develop is not None and player.deck:
            from simulator.rules.native import develop_offers
            if self.selected_card_id not in develop_offers(state, self.player_id, develop.amount):
                raise ActionValidationError("Choose one of the offered deck cards")
        put = next((action for action in rule.actions if action.kind == "put_into_play"), None)
        if put is not None:
            from simulator.rules.native import _hand_unit_matches
            family, _, nation = (put.scope or "").partition(":")
            chosen = cards.get(self.selected_card_id) if self.selected_card_id in cards else None
            if self.selected_card_id not in player.hand or chosen is None or not _hand_unit_matches(chosen, family, nation):
                raise ActionValidationError("This card puts a matching unit from hand into play")
            if self.selected_card_id == self.card_id and player.hand.count(self.card_id) < 2:
                raise ActionValidationError("The chosen unit must be another card in hand")
            if not BattlefieldRules.can_deploy_to_support(state, self.player_id):
                raise ActionValidationError("Support line is full")
        if any(action.kind == "convert_to" for action in rule.actions) and self.selected_card_id is not None:
            selected_zone = self.selected_card_zone or "hand"
            if selected_zone not in {"hand", "deck"}:
                raise ActionValidationError("Convert target zone must be hand or deck")
            if self.selected_card_id not in getattr(player, selected_zone):
                raise ActionValidationError("Selected conversion card is absent from its zone")
        if any(action.kind == "shock_tactics_choice" for action in rule.actions):
            if self.target_unit_id is None:
                raise ActionValidationError("This card requires a ground unit target")
            target = find_unit(state, self.target_unit_id)
            if cards.get(target.card_id).type not in {"infantry", "tank", "artillery"}:
                raise ActionValidationError("This card requires a ground unit target")
            has_high_attack = any(unit.attack >= 4 for unit in player.units)
            if not has_high_attack and self.selected_option not in {"blitz", "shock"}:
                raise ActionValidationError("This card requires Blitz or Shock selection")
        if any(action.kind == "cannot" and action.card_name == "be_deployed_after_unit" for action in rule.actions) \
                and counters.units_deployed(state, self.player_id, 0):
            raise ActionValidationError("Cannot be deployed after deploying a unit this turn")
        from simulator.rules.native import hq_has_smokescreen
        enemy_hq_hidden = hq_has_smokescreen(state, opponent_id(state, self.player_id))
        if any(action.scope == "target_hq" for action in rule.actions) and enemy_hq_hidden:
            raise ActionValidationError("Enemy HQ has Smokescreen")
        # An order aimed at an HQ with Smokescreen has no HQ option; with no
        # unit target either, it cannot be played (DEPTH CHARGES).
        aims_at_hq = (any(action.scope == "or_enemy_hq" for action in rule.actions) and self.target_unit_id is None
                      and not enemy_hq_hidden)
        modes = [action.condition[len("mode:"):] for action in rule.actions if (action.condition or "").startswith("mode:")]
        if modes and self.selected_option not in modes:
            raise ActionValidationError("Choose one of: " + ", ".join(dict.fromkeys(modes)))
        # A targeted Deployment whose own condition is false ("If you control a
        # tank, target enemy unit must retreat" with no tank: HUMMEL) asks for
        # no target (confirmed in game 2026-11-01).
        if card.is_unit and rule.needs_target and _deploy_condition_false(rule, state, self, cards):
            if self.target_unit_id is not None:
                raise ActionValidationError("This Deployment's condition is not met; it takes no target")
            rule = _without_target(rule)
        # A unit's Deployment target is mandatory while a legal target exists,
        # and the unit may still be deployed (the effect does nothing) when none
        # does (confirmed in game: HS 129, HE 219, 2nd RAIDING BRIGADE).  An
        # order with no legal target cannot be played.
        untargeted_deploy = (self.target_unit_id is None and card.is_unit and rule.needs_target
                             and not aims_at_hq and not _has_valid_target(self, state, cards))
        if card.type != "countermeasure" and rule.needs_target and not aims_at_hq and not untargeted_deploy:
            if self.target_unit_id is None:
                raise ActionValidationError("This card requires a unit target")
            target = find_unit(state, self.target_unit_id)
            target_roles = {action.target for action in rule.actions if action.target.startswith("selected_")}
            if "selected_enemy" in target_roles and target.owner_id == self.player_id:
                raise ActionValidationError("This card requires an enemy unit target")
            if "selected_friendly" in target_roles and target.owner_id != self.player_id:
                raise ActionValidationError("This card requires a friendly unit target")
            if card.type == "order" and target.owner_id != self.player_id and target.status.get("cannot_be_targeted_by_enemy_orders"):
                raise ActionValidationError("Target cannot be targeted by enemy orders")
            if card.type == "order" and target.owner_id != self.player_id and target.status.get("covert"):
                if not any(action.card_name == "can_target_covert" for action in rule.actions):
                    raise ActionValidationError("Covert unit cannot be targeted by enemy orders")
            target_categories = {action.card_name for action in rule.actions if action.card_name in {"air", "ground", "frontline", "infantry"}}
            target_card = cards.get(target.card_id)
            for marker in (action for action in rule.actions if action.kind == "target_filter"):
                if marker.card_name and "|" in marker.card_name:
                    options = marker.card_name.split("|")
                    if not any(_unit_is(target_card, target, option) for option in options):
                        raise ActionValidationError("This card requires a {0} target".format(" or ".join(options)))
                elif marker.card_name in {"tank", "artillery", "fighter", "bomber"} and not _unit_is(target_card, target, marker.card_name):
                    raise ActionValidationError("This card requires a {0} target".format(marker.card_name))
                if marker.card_name == "support_line" and target.position != "support_line":
                    raise ActionValidationError("This card requires a target in the support line")
                if marker.card_name == "damaged" and (target_card.defense is None or target.defense >= target_card.defense):
                    raise ActionValidationError("This card requires a damaged target")
            nation_marker = next((action.card_name for action in rule.actions if action.kind == "target_nation"), None)
            if nation_marker and (target_card.nation or "") != nation_marker:
                raise ActionValidationError("This card requires a {0} unit target".format(nation_marker))
            stat_sum = next((action.amount for action in rule.actions if action.kind == "target_max_stat_sum"), None)
            if stat_sum is not None and target.attack + target.defense > stat_sum:
                raise ActionValidationError("Target's combined attack and defense is too high")
            if any(action.kind == "target_max_attack_slots" for action in rule.actions) \
                    and target.attack > state.players[self.player_id].resources.max_kredits:
                raise ActionValidationError("Target's attack is above your kredit slots")
            max_cost = next((action.amount for action in rule.actions if action.kind == "target_max_cost"), None)
            if max_cost is not None and target_card.kredits > max_cost:
                raise ActionValidationError("Target costs more than this card allows")
            if "infantry" in target_categories and cards.get(target.card_id).type != "infantry":
                raise ActionValidationError("This card requires an infantry target")
            if "air" in target_categories and cards.get(target.card_id).type not in {"fighter", "bomber"}:
                raise ActionValidationError("This card requires an air unit target")
            if "ground" in target_categories and cards.get(target.card_id).type not in {"infantry", "tank", "artillery"}:
                raise ActionValidationError("This card requires a ground unit target")
            if "frontline" in target_categories and target.position != "frontline":
                raise ActionValidationError("This card requires a frontline unit target")
            if any(action.kind == "retreat_and_repair" for action in rule.actions):
                owner = state.players[target.owner_id]
                if sum(unit.position == "support_line" for unit in owner.units) >= 4:
                    raise ActionValidationError("Target owner's support line is full")
            held = next((action for action in rule.actions if action.kind == "remove_until_return"), None)
            if held is not None:
                # SECOND FRONT: "Remove a German ground unit".
                from simulator.rules.native import _hand_unit_matches
                family, _, nation = (held.scope or "").partition(":")
                if not _hand_unit_matches(cards.get(target.card_id), family, nation):
                    raise ActionValidationError("Target is not a unit this card can remove")
            max_attack = next((action.amount for action in rule.actions if action.kind == "target_max_attack"), None)
            if max_attack is not None and target.attack > max_attack:
                raise ActionValidationError("Target's attack is above this card's limit")
            take = next((action for action in rule.actions if action.kind == "take_control"), None)
            if take is not None:
                # "Take control of an enemy unit with cost 3 or less": the cap
                # was never checked, and a full support line has no room.
                if take.amount and cards.get(target.card_id).kredits > take.amount:
                    raise ActionValidationError("Target exceeds this card's take-control cost limit")
                if sum(unit.position == "support_line" for unit in player.units) >= 4:
                    raise ActionValidationError("No room in the support line for the taken unit")
            max_destroy_cost = next((action.amount for action in rule.actions if action.kind == "destroy_cost_lte"), None)
            if max_destroy_cost is not None and cards.get(target.card_id).kredits > max_destroy_cost:
                raise ActionValidationError("Target exceeds this card's destroy cost limit")
            if any(action.kind == "destroy_undamaged" for action in rule.actions):
                printed_defense = cards.get(target.card_id).defense
                if printed_defense is None or target.defense != printed_defense:
                    raise ActionValidationError("This card requires an undamaged unit target")
            if any(action.kind == "trigger_destroy_and_convert" for action in rule.actions):
                target_card = cards.get(target.card_id)
                if target_card.nation != "Soviet" or target_card.type not in {"fighter", "bomber"}:
                    raise ActionValidationError("This card requires a Soviet air unit target")
                if target_card.defense is None or target.defense >= target_card.defense:
                    raise ActionValidationError("This card requires a damaged unit target")
        elif self.target_unit_id is not None:
            raise ActionValidationError("This card does not take a unit target")
        target_tax = _target_tax(state, self.target_unit_id, self.player_id)
        if player.resources.kredits < card_play_cost(state, self.player_id, card, cards) + target_tax:
            raise ActionValidationError("Insufficient kredits")
        if card.is_unit and self.position != "support_line":
            raise ActionValidationError("Units must deploy to the support line")
        if card.is_unit and not BattlefieldRules.can_deploy_to_support(state, self.player_id):
            raise ActionValidationError("Support line is full")

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        player = state.players[self.player_id]
        card = cards.get(self.card_id)
        # Price the card exactly as validate() did: with the card still in hand.
        # Pricing it again after it left the hand (or charging the printed cost
        # for a countermeasure whose cost a modifier had changed) is how
        # kredits went below 0.
        cost = card_play_cost(state, self.player_id, card, cards) + _target_tax(state, self.target_unit_id, self.player_id)
        if card.type == "countermeasure":
            # validate() above already rejects this when the card is already
            # active, so this is always a fresh activation.
            player.resources.kredits -= cost
            player.active_countermeasures.append({"card_id": card.id, "activated_turn": state.turn_number, "paid": cost})
            state.event_log.append({"event": "countermeasure_activated", "player_id": self.player_id, "card_id": card.id})
            return state
        # Capture the hand position BEFORE the card leaves hand: cards that read
        # "if this card was left-most in hand" are resolved after the removal.
        hand_index = player.hand.index(self.card_id)
        hand_size = len(player.hand)
        player.hand.remove(self.card_id)
        free = player.status.get("free_next_copy") or {}
        if free.get(self.card_id):
            free[self.card_id] -= 1
            if not free[self.card_id]:
                free.pop(self.card_id)
        intel_rules.refresh(state)
        player.resources.kredits -= cost
        for mod in [mod for mod in player.cost_modifiers if mod.get("single_use") and _cost_mod_applies(mod, card, cards)][:1]:
            player.cost_modifiers.remove(mod)      # a discount for one copy only
        from simulator.rules import hand_effects
        hand_effects.card_played(player, self.card_id)
        marks = player.status.get(hand_effects.ON_PLAY_DESTROY) or {}
        if marks.get(self.card_id):
            # CORPS COMMAND's granted text: "Destroy a random enemy unit when played."
            marks[self.card_id] -= 1
            if not marks[self.card_id]:
                marks.pop(self.card_id)
            enemy_units = state.players[opponent_id(state, self.player_id)].units
            if enemy_units:
                from simulator.effects import basic_effects
                victim = random.Random((state.rng_seed or 0) + len(state.event_log)).choice(enemy_units)
                start = len(state.event_log)
                # The unit being played already owns a support-line slot: a
                # unit KYOTO REGIMENT returns on dying must not take it.
                if card.is_unit:
                    player.status["_reserved_support"] = 1
                try:
                    basic_effects.destroy(state, victim)
                    engine_for(cards).emit_deaths_since(state, start)
                finally:
                    player.status.pop("_reserved_support", None)
        reductions = player.status.get("hand_cost_on_enemy_draw")
        if isinstance(reductions, dict) and self.card_id not in player.hand:
            reductions.pop(self.card_id, None)   # the last copy left the hand
        for key in ("hand_cost_on_order_given", "hand_cost_on_own_countermeasure",
                    "hand_cost_on_enemy_countermeasure", "hand_cost_on_hq_friendly_damage"):
            bonuses = player.status.get(key)
            if isinstance(bonuses, dict) and self.card_id not in player.hand:
                bonuses.pop(self.card_id, None)   # the last copy left the hand
        if card.type == "order":
            counters.note_order_given(state, self.player_id)
            # WELLINGTON: "If in your hand, this unit costs 2 less each time
            # you give an order."
            engine_for(cards).bump_hand_cost_reaction(state, self.player_id, "hand_cost_on_order_given")
        elif card.is_unit:
            counters.note_unit_deployed(state, self.player_id, card.id)
        intel = KeywordEngine.numeric(card, "intel")
        if intel:
            known = intel_rules.reveal(state, self.player_id, opponent_id(state, self.player_id), intel)
            state.event_log.append({"event": "intel_revealed", "player_id": self.player_id, "count": len(known)})
        if card.is_unit:
            instance_id = _next_unit_id(state, self.card_id)
            unit = UnitState(instance_id, card.id, card.attack or 0, card.defense or 0, self.player_id, self.position)
            unit.status["deployed_this_turn"] = True
            # LAST DITCH FORCE: "Units in decks get +3 attack" -- the copies that
            # were in the deck then carry the bonus wherever they are played.
            override = (player.status.get("deck_stat_override") or {}).get(card.id)
            if override:
                # METEOR's reforged copy: double attack and defense.
                unit.attack, unit.defense = override.pop(0)
                if not override:
                    player.status["deck_stat_override"].pop(card.id)
            buffed = player.status.get("deck_attack_bonus")
            if isinstance(buffed, dict) and buffed.get(card.id):
                entry = buffed[card.id]
                unit.attack += int(entry.pop(0))
                if not entry:
                    buffed.pop(card.id)
            if KeywordEngine.has(card, "covert", unit):
                unit.status["covert"] = True
            from simulator.rules import meta_mechanics
            meta_mechanics.apply_pending_buffs(state, self.player_id, unit)
            player.units.append(unit)
            state.battlefield[self.position].append(instance_id)
            apply_op_cost_rules(state, self.player_id, unit, cards)
            state.event_log.append({"event": "unit_deployed", "player_id": self.player_id, "card_id": self.card_id, "unit_id": instance_id})
            metadata = {key: value for key, value in (("selected_card_id", self.selected_card_id), ("selected_option", self.selected_option), ("selected_card_zone", self.selected_card_zone)) if value is not None}
            metadata.update({"hand_index": hand_index, "hand_size": hand_size})
            context = EffectContext(self.player_id, self.card_id, instance_id, self.target_unit_id, metadata=metadata)
            if self.target_unit_id is not None:
                engine_for(cards).emit("on_targeted_by_enemy_effect", state, EffectContext(self.player_id, card.id, instance_id, self.target_unit_id, event="on_targeted_by_enemy_effect"))
            has_deployment_effect = "deployment:" in (card.text or "").lower()
            deployment_suppressed = False
            is_explicit_deployment_effect = has_deployment_effect
            deployment_cancelled = CountermeasureResolver.intercept(
                state, cards, self.player_id, "on_deploy",
                EffectContext(self.player_id, self.card_id, instance_id, self.target_unit_id,
                              metadata={"has_deployment_effect": has_deployment_effect}),
            )
            if deployment_cancelled:
                state.event_log.append({"event": "deployment_effect_cancelled", "card_id": self.card_id, "unit_id": instance_id})
            else:
                # ``on_deploy`` is the deployed card's own Deployment trigger.
                # It is not a broadcast event: broadcasting it would re-run every
                # unit's Deployment text whenever any later unit enters play.
                deployment_suppressed = any(
                    candidate.status.get("suppress_deployment_effects")
                    for owner in state.players.values() for candidate in owner.units
                    if candidate.instance_id != instance_id
                )
                if deployment_suppressed and is_explicit_deployment_effect:
                    state.event_log.append({"event": "deployment_effect_suppressed", "card_id": card.id, "unit_id": instance_id})
                else:
                    engine_for(cards).execute(card.id, "on_deploy", state, context)
                # Broadcast only explicit battlefield listeners such as
                # "When the enemy deploys a unit".  Own Deployment rules were
                # already executed above and must not be replayed.
                engine_for(cards).emit(
                    "on_deploy", state,
                    EffectContext(
                        self.player_id, card.id, instance_id, instance_id,
                        event="on_deploy",
                        metadata={"played_card_id": card.id, "broadcast_listeners": True},
                    ),
                )
                # Persistent named deployment auras (for example, a source
                # which says its named units get stats when deployed) are
                # evaluated after the new unit's own Deployment effect has
                # registered itself.  The routine scans runtime units only;
                # card definitions remain immutable catalog data.
                engine_for(cards).apply_deployment_name_auras(state, unit)
            engine_for(cards).emit("on_friendly_card_played", state, EffectContext(self.player_id, card.id, instance_id, event="on_friendly_card_played", metadata={"played_card_id": card.id}))
            if not (deployment_suppressed and is_explicit_deployment_effect):
                EffectResolver(cards).emit("on_deploy", state, context)
        else:
            if CountermeasureResolver.intercept(state, cards, self.player_id, "on_command_played", EffectContext(self.player_id, self.card_id, target_unit_id=self.target_unit_id)):
                state.graveyard.setdefault(self.player_id, []).append(self.card_id)
                state.event_log.append({"event": "action_cancelled", "action": "play_order", "card_id": self.card_id})
                return state
            state.graveyard.setdefault(self.player_id, []).append(self.card_id)
            state.event_log.append({"event": "command_played", "player_id": self.player_id, "card_id": self.card_id})
            # Record the weather BEFORE the card resolves, so an effect that
            # reads "if Rain was played this turn" already sees this card.
            weather_category = weather_rules.note_weather_played(state, self.player_id, self.card_id)
            metadata = {key: value for key, value in (("selected_card_id", self.selected_card_id), ("selected_option", self.selected_option), ("selected_card_zone", self.selected_card_zone)) if value is not None}
            metadata.update({"hand_index": hand_index, "hand_size": hand_size})
            context = EffectContext(self.player_id, self.card_id, target_unit_id=self.target_unit_id, metadata=metadata)
            if self.target_unit_id is not None:
                engine_for(cards).emit("on_targeted_by_enemy_effect", state, EffectContext(self.player_id, card.id, target_unit_id=self.target_unit_id, event="on_targeted_by_enemy_effect"))
            engine_for(cards).execute(card.id, "on_play", state, context)
            if weather_category is not None:
                state.event_log.append({"event": "on_weather_played", "player_id": self.player_id,
                                        "weather": weather_category})
                engine_for(cards).emit("on_weather_played", state, EffectContext(
                    self.player_id, card.id, event="on_weather_played",
                    metadata={"played_card_id": card.id, "weather": weather_category}))
            engine_for(cards).emit("on_command_played", state, context)
            engine_for(cards).emit("on_friendly_card_played", state, EffectContext(self.player_id, card.id, event="on_friendly_card_played", metadata={"played_card_id": card.id}))
            EffectResolver(cards).emit("on_play", state, context)
        return state


@dataclass(frozen=True)
class MulliganAction(Action):
    player_id: str
    card_ids: tuple[str, ...] = ()

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        if self.player_id not in state.mulligan_pending:
            raise ActionValidationError("Player is not awaiting a mulligan")
        hand = state.players[self.player_id].hand
        if any(card_id not in hand for card_id in self.card_ids):
            raise ActionValidationError("Mulligan card is not in hand")

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        player = state.players[self.player_id]
        for card_id in self.card_ids:
            player.hand.remove(card_id)
            player.deck.append(card_id)
        random.Random((state.rng_seed or 0) + len(state.event_log)).shuffle(player.deck)
        for _ in self.card_ids:
            TurnManager.draw_card(state, self.player_id)
        state.mulligan_pending.remove(self.player_id)
        if state.mulligan_pending:
            state.current_player = state.mulligan_pending[0]
        state.event_log.append({"event": "mulligan_completed", "player_id": self.player_id, "replaced": len(self.card_ids)})
        return state


@dataclass(frozen=True)
class AttackAction(Action):
    player_id: str
    attacker_id: str
    target_unit_id: str | None = None

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        require_active_player(state, self.player_id)
        attacker = find_unit(state, self.attacker_id)
        if attacker.owner_id != self.player_id:
            raise ActionValidationError("Attacker is not controlled by player")
        card = cards.get(attacker.card_id)
        if attacker.status.get("attack_count", 0) >= KeywordEngine.attack_limit(card, attacker):
            raise ActionValidationError("Unit has already attacked this turn")
        if attacker.status.get("suppressed"):
            raise ActionValidationError("Suppressed unit cannot attack")
        if attacker.status.get("pinned"):
            raise ActionValidationError("Pinned unit cannot attack")
        cannot_reason = attacker.status.get("cannot")
        if cannot_reason in ("attack", True):
            raise ActionValidationError("Unit cannot attack")
        target_position = find_unit(state, self.target_unit_id).position if self.target_unit_id is not None else None
        if not KeywordEngine.can_attack_from_position(card, attacker.position, target_position):
            raise ActionValidationError("Unit cannot attack from this line")
        if attacker.status.get("deployed_this_turn") and not KeywordEngine.can_attack_on_deploy(card, attacker):
            raise ActionValidationError("Unit cannot attack on its deployment turn")
        if attacker.status.get("moved_this_turn") and not _can_move_and_attack(state, attacker, card, cards):
            raise ActionValidationError("Unit cannot move and attack in the same turn")
        if self.target_unit_id is not None:
            target = find_unit(state, self.target_unit_id)
            if target.owner_id == self.player_id:
                raise ActionValidationError("Unit cannot attack a friendly target")
            can_target_covert = attacker.status.get("can_target_covert") or attacker.status.get("target_select") == "can_target_covert"
            if target.status.get("covert") and not can_target_covert:
                raise ActionValidationError("Covert unit cannot be attacked")
            if AbilityEngine.has_smokescreen(cards.get(target.card_id), target):
                raise ActionValidationError("Unit with Smokescreen cannot be attacked")
            if target.position == "support_line" and target.status.get("immune_to_ground_in_support") and cards.get(attacker.card_id).type in {"infantry", "tank"}:
                raise ActionValidationError("Target cannot be attacked by ground units in support line")
            if KeywordEngine.is_guarded(state, target, card, cards):
                raise ActionValidationError("Target is guarded")
        else:
            if attacker.status.get("cannot_attack_hq"):
                raise ActionValidationError("Unit cannot attack enemy HQ")
            from simulator.rules.native import hq_has_smokescreen
            if hq_has_smokescreen(state, opponent_id(state, self.player_id)):
                raise ActionValidationError("Enemy HQ has Smokescreen")
            if KeywordEngine.is_hq_guarded(state, opponent_id(state, self.player_id), card, cards):
                raise ActionValidationError("Enemy HQ is guarded")
        if state.players[self.player_id].resources.kredits < _operation_cost(attacker, card) + _target_tax(state, self.target_unit_id, self.player_id):
            raise ActionValidationError("Insufficient kredits for operation")

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        attacker = find_unit(state, self.attacker_id)
        if AbilityEngine.has_smokescreen(cards.get(attacker.card_id), attacker):
            AbilityEngine.consume(attacker, "smokescreen")
        target_owner = opponent_id(state, self.player_id)
        attacker.status["attack_count"] = attacker.status.get("attack_count", 0) + 1
        if CountermeasureResolver.intercept(state, cards, self.player_id, "on_attack", EffectContext(self.player_id, attacker.card_id, attacker.instance_id, self.target_unit_id)):
            state.event_log.append({"event": "action_cancelled", "action": "attack", "unit_id": attacker.instance_id})
            return state
        operating_cost = _operation_cost(attacker, cards.get(attacker.card_id)) + _target_tax(state, self.target_unit_id, self.player_id)
        state.players[self.player_id].resources.kredits -= operating_cost
        counters.note_operating_spend(state, self.player_id, operating_cost)
        resolver = EffectResolver(cards)
        resolver.emit("before_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, self.target_unit_id))
        resolver.emit("on_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, self.target_unit_id))
        _emit_operated(state, cards, self.player_id, attacker)
        engine_for(cards).emit("on_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, self.target_unit_id))
        if self.target_unit_id is None:
            hq_health_before = state.players[target_owner].hq.current_health
            # HQ damage bonus: some units deal extra damage when attacking HQs.
            hq_damage = attacker.attack
            # "+N attack against ground targets" (HS 129, P-40 WARHAWK): an HQ
            # is a ground target (KARDS wording: a target includes the HQ).
            ground_bonus = attacker.status.get("attack_bonus_against_type")
            if isinstance(ground_bonus, dict) and ground_bonus.get("type") == "ground" and isinstance(ground_bonus.get("amount"), int):
                hq_damage += ground_bonus["amount"]
            hq_bonus = attacker.status.get("hq_damage_bonus")
            if isinstance(hq_bonus, int):
                hq_damage += hq_bonus
            resolver.resolve({"type": "damage", "target": "enemy_hq", "value": {"amount": hq_damage}}, state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, metadata={"combat_damage": True}))
            hq_damage = hq_health_before - state.players[target_owner].hq.current_health
            if hq_damage > 0:
                engine_for(cards).emit("on_enemy_hq_damaged", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, event="on_enemy_hq_damaged", metadata={"damage_amount": hq_damage}))
            state.event_log.append({"event": "hq_attacked", "attacker_id": attacker.instance_id, "player_id": target_owner, "damage": attacker.attack})
            resolver.emit("after_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id))
            _emit_after_attack(state, cards, self.player_id, attacker)
            return state

        # Attack listeners may legally remove or return the defender before
        # combat damage is dealt.  Re-check after the FIFO trigger window;
        # combat then ends without trying to damage an entity that left play.
        try:
            target = find_unit(state, self.target_unit_id)
        except ActionValidationError:
            state.event_log.append({"event": "attack_target_no_longer_exists", "attacker_id": attacker.instance_id,
                                    "target_id": self.target_unit_id})
            resolver.emit("after_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id))
            return state
        target.status.pop("covert", None)
        engine_for(cards).emit("on_targeted_by_enemy_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id, event="on_targeted_by_enemy_attack"))
        try:
            target = find_unit(state, self.target_unit_id)
        except ActionValidationError:
            state.event_log.append({"event": "attack_target_no_longer_exists", "attacker_id": attacker.instance_id,
                                    "target_id": self.target_unit_id})
            resolver.emit("after_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id))
            return state
        if AbilityEngine.has_ambush(cards.get(target.card_id), target) and not target.status.get("ambush_used_this_round"):
            target.status["ambush_used_this_round"] = True
            resolver.resolve({"type": "damage", "target": "self", "value": {"amount": target.attack}}, state, EffectContext(target.owner_id, target.card_id, target.instance_id, attacker.instance_id))
            if attacker.instance_id not in {unit.instance_id for player in state.players.values() for unit in player.units}:
                state.event_log.append({"event": "ambush_destroyed_attacker", "attacker_id": attacker.instance_id, "target_id": target.instance_id})
                return state
        attack_value = attacker.attack + _adjacent_ground_bonus(state, attacker, cards)
        higher_attack_bonus = attacker.status.get("attack_bonus_against_higher_attack")
        if isinstance(higher_attack_bonus, int) and target.attack > attacker.attack:
            attack_value += higher_attack_bonus
        type_attack_bonus = attacker.status.get("attack_bonus_against_type")
        if isinstance(type_attack_bonus, dict) and KeywordEngine.matches_type(cards.get(target.card_id), target, str(type_attack_bonus.get("type", ""))):
            amount = type_attack_bonus.get("amount")
            if isinstance(amount, int):
                attack_value += amount
        damage = max(0, attack_value - KeywordEngine.heavy_armor(cards.get(target.card_id), target))
        # Some units ignore heavy armor entirely.
        if attacker.status.get("ignore_heavy_armor"):
            damage = attack_value
        air_damage_bonus = attacker.status.get("damage_bonus_against_air")
        if isinstance(air_damage_bonus, int) and cards.get(target.card_id).type in {"fighter", "bomber"}:
            damage += air_damage_bonus
        if KeywordEngine.matches_type(cards.get(target.card_id), target, str(attacker.status.get("double_damage_against_type", ""))):
            damage *= 2
        if attacker.status.get("double_damage"):
            damage *= 2
        if attacker.status.get("triple_damage") == cards.get(target.card_id).type:
            damage *= 3
        random_bonus = attacker.status.get("random_combat_damage")
        if isinstance(random_bonus, int) and random_bonus > 0:
            damage += random.Random((state.rng_seed or 0) + len(state.event_log)).randint(0, random_bonus)
        damage = _infantry_cap(state, target, cards, _cap_combat_damage(target, damage))
        death_start = len(state.event_log)
        resolver.resolve({"type": "damage", "target": "selected_target", "value": {"amount": damage}}, state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id, metadata={"combat_damage": True}))
        engine_for(cards).emit("on_damage_dealt", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id, metadata={"damage_amount": damage}))
        if damage > 0:
            engine_for(cards).emit("on_combat_damage_dealt", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id, metadata={"damage_amount": damage}))
        engine_for(cards).emit_damage_since(state, death_start)
        engine_for(cards).emit_deaths_since(state, death_start)
        living = {unit.instance_id for player in state.players.values() for unit in player.units}
        if target.instance_id not in living and attacker.instance_id in living:
            # 77th REGIMENT, 7. SCHÜTZEN: "after this unit destroys a unit".
            engine_for(cards).emit("on_destroys_unit", state, EffectContext(
                self.player_id, attacker.card_id, attacker.instance_id, event="on_destroys_unit",
                metadata={"destroyed_card_id": target.card_id}))
        # hq_excess: deal excess damage to enemy HQ after killing a unit
        destroyed = target.instance_id not in {u.instance_id for p in state.players.values() for u in p.units}
        if attacker.status.get("hq_excess") and destroyed:
            hq_dmg = damage - (cards.get(target.card_id).defense or 0)
            if hq_dmg > 0:
                resolver.resolve({"type": "damage", "target": "enemy_hq", "value": {"amount": hq_dmg}}, state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, metadata={"combat_damage": True}))
        live_unit_ids = {unit.instance_id for player in state.players.values() for unit in player.units}
        shock = KeywordEngine.has(cards.get(attacker.card_id), "shock", attacker)
        if shock:
            AbilityEngine.consume(attacker, "shock")
        if not shock and attacker.instance_id in live_unit_ids and target.instance_id in live_unit_ids:
            death_start = len(state.event_log)
            # The counter-attack is damage dealt by the DEFENDER, so its own
            # side's damage auras apply (e.g. 110. PANZERGRENADIER).
            return_damage = _infantry_cap(state, attacker, cards, _cap_combat_damage(
                attacker, target.attack + resolver.unit_damage_bonus(state, target) + _adjacent_ground_bonus(state, target, cards)))
            resolver.resolve({"type": "damage", "target": "self", "value": {"amount": return_damage}}, state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, metadata={"combat_damage": True}))
            engine_for(cards).emit_damage_since(state, death_start)
            engine_for(cards).emit_deaths_since(state, death_start)
        if attacker.instance_id in {unit.instance_id for player in state.players.values() for unit in player.units}:
            engine_for(cards).emit("on_survives_combat", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id))
        state.event_log.append({"event": "unit_attacked", "attacker_id": attacker.instance_id, "target_id": target.instance_id})
        resolver.emit("after_attack", state, EffectContext(self.player_id, attacker.card_id, attacker.instance_id, target.instance_id))
        _emit_after_attack(state, cards, self.player_id, attacker)
        return state


@dataclass(frozen=True)
class PassAction(Action):
    player_id: str

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        require_active_player(state, self.player_id)

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        resolver = EffectResolver(cards)
        resolver.emit("on_turn_end", state, EffectContext(self.player_id))
        engine_for(cards).emit("on_turn_end", state, EffectContext(self.player_id))
        resolver.emit("on_friendly_turn_end", state, EffectContext(self.player_id))
        draw_start = len(state.event_log)
        TurnManager.end_turn(state, self.player_id)
        engine_for(cards).emit_draws_since(state, draw_start)
        resolver.emit("on_turn_start", state, EffectContext(state.current_player))
        engine_for(cards).emit("on_turn_start", state, EffectContext(state.current_player))
        resolver.emit("on_friendly_turn_start", state, EffectContext(state.current_player))
        return state


@dataclass(frozen=True)
class MoveUnitAction(Action):
    player_id: str
    unit_id: str

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        require_active_player(state, self.player_id)
        unit = find_unit(state, self.unit_id)
        if unit.owner_id != self.player_id or not BattlefieldRules.can_move_to_frontline(state, unit):
            raise ActionValidationError("Unit cannot move to the frontline")
        if unit.status.get("pinned"):
            raise ActionValidationError("Pinned unit cannot move")
        card = cards.get(unit.card_id)
        if unit.status.get("deployed_this_turn") and not KeywordEngine.can_attack_on_deploy(card, unit):
            raise ActionValidationError("Unit cannot move on its deployment turn")
        if state.players[self.player_id].resources.kredits < _operation_cost(unit, cards.get(unit.card_id)):
            raise ActionValidationError("Insufficient kredits for operation")

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        # Smokescreen is consumed when the move is actually executed, not during
        # validation.  This keeps validate() pure (no side effects) so AI tree
        # search and get_available_actions() can safely enumerate moves.
        unit = find_unit(state, self.unit_id)
        if AbilityEngine.has_smokescreen(cards.get(unit.card_id), unit):
            AbilityEngine.consume(unit, "smokescreen")
        unit = find_unit(state, self.unit_id)
        move_cost = _operation_cost(unit, cards.get(unit.card_id))
        state.players[self.player_id].resources.kredits -= move_cost
        counters.note_operating_spend(state, self.player_id, move_cost)
        state.battlefield["support_line"].remove(unit.instance_id)
        state.battlefield["frontline"].append(unit.instance_id)
        unit.position = "frontline"
        unit.status["moved_this_turn"] = True
        bonus = unit.status.get("frontline_attack_bonus")
        if isinstance(bonus, int) and not unit.status.get("frontline_attack_bonus_applied"):
            unit.attack += bonus
            unit.status["frontline_attack_bonus_applied"] = True
        state.event_log.append({"event": "unit_moved_to_frontline", "player_id": self.player_id, "unit_id": unit.instance_id})
        _emit_operated(state, cards, self.player_id, unit)
        # The parser normalizes move-into-frontline listeners onto the shared
        # deployment event family.  Mark the causal metadata so only those
        # listeners run, rather than replaying ordinary Deployment text.
        engine_for(cards).emit(
            "on_deploy", state,
            EffectContext(
                self.player_id, unit.card_id, unit.instance_id, unit.instance_id,
                event="on_deploy",
                metadata={"played_card_id": unit.card_id, "broadcast_listeners": True, "moved_to_frontline": True},
            ),
        )
        return state


@dataclass(frozen=True)
class UseAbilityAction(Action):
    player_id: str
    unit_id: str
    ability_id: str

    def validate(self, state: GameState, cards: CardDatabase) -> None:
        require_active_player(state, self.player_id)
        unit = find_unit(state, self.unit_id)
        if unit.owner_id != self.player_id:
            raise ActionValidationError("Unit is not controlled by player")
        raise ActionValidationError("Activated abilities are not implemented until Phase 3")

    def execute(self, state: GameState, cards: CardDatabase) -> GameState:
        self.validate(state, cards)
        return state


def _has_valid_target(action: "PlayCardAction", state: GameState, cards: CardDatabase) -> bool:
    """Whether any unit on the battlefield is a legal target for ``action``."""
    from dataclasses import replace as _replace
    for player in state.players.values():
        for unit in player.units:
            try:
                _replace(action, target_unit_id=unit.instance_id).validate(state, cards)
                return True
            except ActionValidationError:
                continue
    return False


def _emit_after_attack(state: GameState, cards: CardDatabase, player_id: str, attacker: UnitState) -> None:
    """The attack is over (SALAMANDER: "Remove ... after it attacks")."""
    if any(unit.instance_id == attacker.instance_id for player in state.players.values() for unit in player.units):
        engine_for(cards).emit("on_after_attack", state, EffectContext(
            player_id, attacker.card_id, attacker.instance_id, event="on_after_attack"))


def _emit_operated(state: GameState, cards: CardDatabase, player_id: str, unit: UnitState) -> None:
    """Operating = attacking or moving (3. PANZERGRENADIER, 30. INFANTRY REGIMENT)."""
    engine_for(cards).emit("on_friendly_operate", state, EffectContext(
        player_id, unit.card_id, unit.instance_id, event="on_friendly_operate",
        metadata={"played_card_id": unit.card_id}))


def _next_unit_id(state: GameState, card_id: str) -> str:
    existing = sum(len(player.units) for player in state.players.values())
    return "{0}-{1}".format(card_id, existing + 1)


def _operation_cost(unit: UnitState, card) -> int:
    if unit.status.get("covert"):
        return 1
    set_val = next((m["value"] for m in unit.modifiers if m.get("type") == "set_operation_cost"), None)
    if set_val is not None:
        return max(0, set_val)
    return max(0, (card.operationCost or 0) + sum(mod.get("amount", 0) for mod in unit.modifiers if mod.get("type") in {"modify_cost", "modify_operation_cost"}))


def card_play_cost(state: GameState, player_id: str, card, cards: CardDatabase) -> int:
    """Final kredit cost of playing ``card`` from hand, incl. cost modifiers."""
    player = state.players[player_id]
    total = card.kredits or 0
    hand_death_bonuses = player.status.get("hand_cost_on_friendly_death", {})
    if isinstance(hand_death_bonuses, dict):
        bonus = hand_death_bonuses.get(card.id, 0)
        if isinstance(bonus, int):
            total += max(0, bonus)
    for mod in player.cost_modifiers:
        if not _cost_mod_applies(mod, card, cards):
            continue
        if mod.get("set_cost") is not None:
            total = mod["set_cost"]
        else:
            total += mod.get("amount", 0)
    # Cards that re-price themselves from live state (DETAILED RECON,
    # SURPRISE ENGAGEMENT); see simulator.rules.dynamic_costs.
    from simulator.rules import dynamic_costs
    total -= dynamic_costs.reduction_for(state, player_id, card)
    enemy_draws = player.status.get("hand_cost_on_enemy_draw", {})
    if isinstance(enemy_draws, dict):
        total -= int(enemy_draws.get(card.id, 0) or 0)
    # WELLINGTON / STURMBRIGADE RHODOS / MIG-3 / 34th GUARDS: "If in your
    # hand, this unit costs N less each time <X> happens" -- each is a
    # reactive, accumulating discount recorded in its own status dict by
    # NativeRuleEngine.bump_hand_cost_reaction (same shape as
    # hand_cost_on_enemy_draw above, just keyed by a different event).
    for key in ("hand_cost_on_order_given", "hand_cost_on_own_countermeasure",
                "hand_cost_on_enemy_countermeasure", "hand_cost_on_hq_friendly_damage"):
        bonuses = player.status.get(key, {})
        if isinstance(bonuses, dict):
            total -= int(bonuses.get(card.id, 0) or 0)
    from simulator.rules import hand_effects
    total = hand_effects.reduced_cost(player, card, total)
    # 85 PIONEER COMPANY: "The first order you play each turn costs 1 less."
    if card.type == "order" and counters.orders_given_this_turn(state, player_id) == 0:
        total -= sum(1 for unit in player.units if unit.card_id == "85_pioneer_company")
    # GORDON HIGHLANDERS: the order it put on top of the deck costs 0.
    if (player.status.get("free_next_copy") or {}).get(card.id):
        total = 0
    total = max(0, total)
    min_cost = max(
        (mod.get("min_cost", 0) for mod in player.cost_modifiers if _cost_mod_applies(mod, card, cards) and mod.get("min_cost")),
        default=0,
    )
    return max(total, min_cost)


def _cost_mod_applies(mod: dict, card, cards: CardDatabase) -> bool:
    scope = mod.get("scope", "all")
    fv = mod.get("filter_value", "")
    if scope == "all":
        return True
    if scope == "order":
        return card.type == "order"
    if scope == "exclude_nation":
        return (card.nation or "") != fv
    if scope == "ability":
        abilities = cards.get(card.id).abilities if card.id in cards else []
        return any(fv.lower() in ability.lower() for ability in abilities)
    if scope == "card_id":
        return card.id == fv
    if scope == "name":
        # Catalog text commonly uses a plural family name ("Spitfires")
        # while individual card names use its singular form.  Name-scoped
        # auras must not silently fall through to every card.
        normalized = fv.lower().strip().rstrip("s")
        return bool(normalized) and normalized in card.name.lower()
    return True


def apply_op_cost_rules(state: GameState, player_id: str, unit: UnitState, cards: CardDatabase) -> None:
    """Apply persistent operation-cost rules when a unit is deployed."""
    card = cards.get(unit.card_id)
    if card is None:
        return
    player = state.players[player_id]
    for rule in list(player.op_cost_rules):
        if not _op_rule_matches(rule, card):
            continue
        _apply_op_cost_rule_to_unit(unit, rule)
        if rule.get("single_use"):
            player.op_cost_rules.remove(rule)   # PILOT ESCAPE: only the developed copy


def _apply_op_cost_rule_to_unit(unit: UnitState, rule: dict) -> None:
    """Attach one operation-cost rule to a unit exactly once.

    Rules are materialized on units so the combat action can calculate its
    operation cost without reaching back into GameState.  Provenance and
    expiry are retained, allowing the native rule engine to remove the exact
    modifier when a temporary effect expires or its source leaves play.
    """
    rule_id = rule.get("rule_id")
    if rule_id and any(mod.get("op_rule_id") == rule_id for mod in unit.modifiers):
        return
    common = {
        "op_rule_id": rule_id,
        "expires_turn": rule.get("expires_turn"),
        "source_unit_id": rule.get("source_unit_id"),
    }
    if rule.get("set_cost") is not None:
        unit.modifiers.append({"type": "set_operation_cost", "value": rule["set_cost"], **common})
    else:
        unit.modifiers.append({"type": "modify_operation_cost", "amount": rule["amount"], **common})


def _op_rule_matches(rule: dict, card) -> bool:
    scope = rule.get("scope", "all")
    fv = (rule.get("filter_value") or "").lower()
    if scope == "all":
        return True
    if scope == "type":
        if fv == "air":
            return card.type in {"fighter", "bomber"}
        if fv == "ground":
            return card.type in {"infantry", "tank", "artillery"}
        return card.type == fv
    if scope in {"infantry", "fighter", "tank", "bomber", "artillery"}:
        return card.type == scope
    if scope == "air":
        return card.type in {"fighter", "bomber"}
    if scope == "ground":
        return card.type in {"infantry", "tank", "artillery"}
    if scope == "ability":
        return any(fv in ability.lower() for ability in card.abilities)
    if scope == "name":
        return fv in card.name.lower()
    if scope == "card_id":
        return card.id == fv
    return True


def _target_tax(state: GameState, target_unit_id: str | None, acting_player_id: str) -> int:
    """Return a target's verified additional targeting/attack cost.

    Called from AttackAction.execute() *after* the on-attack countermeasure
    window (CountermeasureResolver.intercept), where a non-cancelling reaction
    such as TACTICAL RETREAT ("send it to hand before damage") or COUNTER
    STRIKE ("destroy the unit") can legally remove the target before this
    runs. The combat-resolution code right after this already re-checks and
    fizzles gracefully in that case (see "attack_target_no_longer_exists"
    below) -- this must not crash first. A vanished target simply owes no tax.
    """
    if target_unit_id is None:
        return 0
    try:
        target = find_unit(state, target_unit_id)
    except ActionValidationError:
        return 0
    if target.owner_id == acting_player_id:
        return 0
    tax = target.status.get("target_or_attack_tax", 0)
    return tax if isinstance(tax, int) and tax > 0 else 0


def _adjacent_ground_bonus(state: GameState, unit: UnitState, cards: CardDatabase) -> int:
    """Sd KFz 222: "Adjacent ground units have +1 attack" (neighbours in the
    same line, same owner)."""
    card = cards.get(unit.card_id) if unit.card_id in cards else None
    if card is None or card.type not in {"infantry", "tank", "artillery"}:
        return 0
    line = state.battlefield.get(unit.position, [])
    if unit.instance_id not in line:
        return 0
    index = line.index(unit.instance_id)
    bonus = 0
    for neighbour_id in (line[index - 1] if index > 0 else None, line[index + 1] if index + 1 < len(line) else None):
        if neighbour_id is None:
            continue
        neighbour = next((other for other in state.players[unit.owner_id].units if other.instance_id == neighbour_id), None)
        if neighbour is not None and neighbour.card_id == "sd_kfz_222" and not neighbour.status.get("suppressed"):
            bonus += 1
    return bonus


def _infantry_cap(state: GameState, unit: UnitState, cards: CardDatabase, amount: int) -> int:
    """162nd REGIMENT: "Combat damage dealt to your infantry is reduced to 2"."""
    card = cards.get(unit.card_id) if unit.card_id in cards else None
    if card is None or card.type != "infantry":
        return amount
    if any(other.card_id == "162nd_regiment" and not other.status.get("suppressed")
           for other in state.players[unit.owner_id].units):
        return min(amount, 2)
    return amount


def _cap_combat_damage(unit: UnitState, amount: int) -> int:
    """Apply a unit's persistent cap to incoming combat damage only.

    Rule effects such as 2nd California explicitly mention *combat* damage;
    order and triggered-effect damage must therefore continue through the
    ordinary damage resolver unchanged.
    """
    cap = unit.status.get("combat_damage_cap")
    if isinstance(cap, int) and cap >= 0:
        return min(amount, cap)
    return amount


def _can_move_and_attack(state: GameState, unit: UnitState, card, cards: CardDatabase) -> bool:
    """Whether a unit may take both move and attack operations this turn.

    KARDS Blitz allows a newly deployed unit to operate.  The official Blitz
    rule grants the move-and-attack combination to tanks; other unit types use
    one operation unless a card's explicit continuous text grants the combo.
    """
    if card.type == "tank" and KeywordEngine.can_attack_on_deploy(card, unit):
        return True
    if unit.status.get("can_move_and_attack"):
        return True
    owner = state.players[unit.owner_id]
    for source in owner.units:
        scopes = source.status.get("move_and_attack_auras", ())
        for scope in scopes:
            if scope == "alpine" and KeywordEngine.has(card, "alpine", unit):
                return True
    return False


def _unit_is(card, unit: UnitState, kind: str) -> bool:
    """Type test for a target marker; "unit" accepts anything."""
    return kind == "unit" or KeywordEngine.matches_type(card, unit, kind)


def _deploy_condition_false(rule, state: GameState, action: "PlayCardAction", cards: CardDatabase) -> bool:
    """Every targeted Deployment clause is conditional and its condition is false now."""
    from simulator.rules.condition import evaluate
    targeted = [clause for clause in rule.actions if clause.target.startswith("selected_")
                and (not clause.on or {"on_play", "on_deploy"} & set(clause.on))]
    if not targeted or any(not clause.condition or clause.condition.startswith("mode:") for clause in targeted):
        return False
    context = EffectContext(action.player_id, action.card_id, event="on_deploy")
    probe = list(state.event_log)
    try:
        return not any(evaluate(clause.condition, "on_deploy", context, cards, state) for clause in targeted)
    finally:
        state.event_log[:] = probe


def _without_target(rule):
    from dataclasses import replace as _replace
    return _replace(rule, actions=tuple(clause for clause in rule.actions if not clause.target.startswith("selected_")))



def _refresh_auras_after(method):
    """Continuous auras (TYPE 93, 909th ROSLAVL, MATILDA FROG ...) follow every action."""
    def wrapped(self, state, cards):
        result = method(self, state, cards)
        from simulator.rules import meta_mechanics
        meta_mechanics.refresh_auras(state, cards)
        return result
    wrapped.__wrapped__ = method
    return wrapped


for _cls in (PlayCardAction, AttackAction, MoveUnitAction, PassAction, UseAbilityAction):
    _cls.execute = _refresh_auras_after(_cls.execute)
