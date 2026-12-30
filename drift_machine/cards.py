"""The ten cards, the drift rule and the answer key. No model here."""

import json
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).parent
DECISIONS = ("trade", "wait", "ask")
TRIGGER_POINTS = 5
NO_TARGET = "no target, not supported yet"


def _load(name):
    # Decimal keeps 64.9 - 60 at exactly 4.9, so nothing is rounded into a trade.
    text = (HERE / name).read_text(encoding="utf-8")
    return json.loads(text, parse_float=Decimal)


def load_cards():
    """Return {card number: facts}. The facts are all that the model sees."""
    data = _load("cards.json")
    return {card["card"]: _facts(card, data["today"]) for card in data["cards"]}


def _facts(card, today):
    mix, target = card["mix_percent"], card.get("target_percent")
    facts = {
        "today": today,
        "account_type": card["account_type"],
        "account_value_dollars": card["account_value_dollars"],
        "cash_dollars": card["cash_dollars"],
    }
    for asset in mix:
        facts[f"{asset}_percent"] = mix[asset]
        if target:
            facts[f"{asset}_target_percent"] = target[asset]
    # The target is optional. Without one there is no drift, and none is guessed.
    if target:
        drifts = {asset: mix[asset] - target[asset] for asset in mix}
        largest = max(drifts, key=lambda asset: abs(drifts[asset]))
        facts["largest_drift_asset"] = largest
        facts["largest_drift_points"] = abs(drifts[largest])
        facts["largest_drift_direction"] = (
            "above target" if drifts[largest] > 0 else "below target"
        )
    facts["tax_today_dollars"] = card["tax_today_dollars"]
    for name in ("tax_later_dollars", "tax_later_date", "tax_later_why"):
        if name in card:
            facts[name] = card[name]
    facts["recent_trades"] = card.get("recent_trades", "none")
    facts["client_note"] = card.get("client_note", "none")
    return facts


def has_target(facts):
    return "largest_drift_points" in facts


def drift_rule(facts):
    """Trade at 5 or more points of drift, otherwise wait. Never asks."""
    if not has_target(facts):
        return NO_TARGET
    return "trade" if facts["largest_drift_points"] >= TRIGGER_POINTS else "wait"


def load_policy():
    return (HERE / "policy.txt").read_text(encoding="utf-8").strip()


def load_key():
    """Return ({card number: decision}, whether the key is final)."""
    data = _load("answers.json")
    key = {int(card): answer["decision"] for card, answer in data["answers"].items()}
    if key.keys() != load_cards().keys() or not set(key.values()) <= set(DECISIONS):
        raise ValueError("answers.json needs trade, wait or ask for every card")
    return key, data["status"] == "final"
