"""Command line: show the cards, run the drift rule, ask the model."""

import argparse
import os
import sys
import time
from statistics import median

from .cards import (
    NO_TARGET,
    drift_rule,
    has_target,
    load_cards,
    load_key,
    load_policy,
)
from .model import (
    COMPARE_MODELS,
    DEFAULT_HOST,
    DEFAULT_MODEL,
    BadAnswer,
    OllamaError,
    decide,
    load_model,
)


def card_number(text):
    cards = load_cards()
    if text == "all":
        return list(cards)
    if text.isdecimal() and int(text) in cards:
        return [int(text)]
    raise argparse.ArgumentTypeError(f"pick a card from 1 to {len(cards)}, or all")


def show(number, facts):
    print(f"Card {number}")
    for name, value in facts.items():
        shown = f"{value:,}" if name.endswith("_dollars") and value != str(value) else value
        print(f"  {name.replace('_', ' ')}: {shown}")
    print()


def run_decide(numbers, model, host):
    cards, policy = load_cards(), load_policy()
    key, final = load_key()
    print(f"Model: {model}")
    if not final:
        print("The answer key and policy are drafts, so the key stays hidden.")
    right = scored = 0
    for number in numbers:
        facts = cards[number]
        print(f"\nCard {number}", flush=True)
        if not has_target(facts):
            print(f"  Skipped: {NO_TARGET}")
            continue
        decision = None
        try:
            answer = decide(facts, policy, model, host)
        except OllamaError as error:
            print(error, file=sys.stderr)
            return 1
        except BadAnswer as error:
            print(f"  Unusable answer, counts as wrong: {error}")
            print(f"  Raw answer: {error.raw}")
        else:
            decision = answer["decision"]
            print(f"  Decision: {decision}")
            print(f"  Reason: {answer['reason']}")
            for fact in answer["facts_used"]:
                print(f"  Fact used: {fact['name']} = {fact['value']}")
        print(f"  Drift rule: {drift_rule(facts)}")
        if final:
            scored += 1
            right += decision == key[number]
            print(f"  Answer key: {key[number]}")
    if scored:
        print(f"\nModel right on {right} of {scored}")
    return 0


def run_model(cards, policy, model, host):
    """Return the model's decision on every card and the seconds each one took."""
    load_model(model, host)
    decisions, seconds = {}, []
    for number, facts in cards.items():
        print(f"{model}: card {number} of {len(cards)}", file=sys.stderr)
        start = time.perf_counter()
        try:
            decisions[number] = decide(facts, policy, model, host)["decision"]
        except BadAnswer:
            decisions[number] = "unusable"
        seconds.append(time.perf_counter() - start)
    return decisions, seconds


def run_compare(models, host):
    cards, policy = load_cards(), load_policy()
    for number in [n for n, facts in cards.items() if not has_target(facts)]:
        print(f"Card {number} skipped: {NO_TARGET}", file=sys.stderr)
        del cards[number]
    if not cards:
        return 1
    key, final = load_key()
    rule = {number: drift_rule(facts) for number, facts in cards.items()}
    columns, times, failed = {"drift rule": rule}, {"drift rule": "-"}, False
    for model in dict.fromkeys(models):
        try:
            columns[model], seconds = run_model(cards, policy, model, host)
        except OllamaError as error:
            print(f"Left out {model}. {error}", file=sys.stderr)
            failed = True
        else:
            times[model] = f"{median(seconds):.1f} s"
    if len(columns) == 1:
        return 1

    # Totals only: a draft answer to a single card is never shown.
    matches = {
        name: f"{sum(column[n] == key[n] for n in cards)} of {len(cards)}"
        for name, column in columns.items()
    }
    rows = [["Card", *columns]]
    rows += [[str(n), *(column[n] for column in columns.values())] for n in cards]
    rows.append(["Matches key" if final else "Matches draft key", *matches.values()])
    rows.append(["Median time", *(times[name] for name in columns)])
    widths = [max(map(len, column)) for column in zip(*rows)]
    for row in rows:
        print("  ".join(map(str.ljust, row, widths)).rstrip())
    if not final:
        print("\nThe answer key and policy are drafts, so these are not real scores.")
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="drift-machine", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("show", "print the facts on a card"),
        ("rule", "print what the drift rule says"),
        ("decide", "ask the model for a decision"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("card", type=card_number, help="a card number, or all")
    command.add_argument(
        "--model",
        default=os.environ.get("DRIFT_MODEL", DEFAULT_MODEL),
        help="Ollama model (default: %(default)s, or set DRIFT_MODEL)",
    )
    compare = commands.add_parser("compare", help="run all ten cards on several models")
    compare.add_argument(
        "models",
        nargs="*",
        default=COMPARE_MODELS,
        help=f"Ollama models (default: {' '.join(COMPARE_MODELS)})",
    )
    for needs_ollama in (command, compare):
        needs_ollama.add_argument(
            "--host", default=DEFAULT_HOST, help="Ollama address (default: %(default)s)"
        )
    args = parser.parse_args(argv)

    if args.command == "decide":
        return run_decide(args.card, args.model, args.host)
    if args.command == "compare":
        return run_compare(args.models, args.host)
    cards = load_cards()
    for number in args.card:
        if args.command == "show":
            show(number, cards[number])
        else:
            print(f"Card {number}: {drift_rule(cards[number])}")
    return 0
