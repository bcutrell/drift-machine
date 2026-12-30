import contextlib
import io
import json
import re
import threading
import unittest
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from drift_machine import cards, cli, model

# Not one of the ten cards.
FACTS = {
    "largest_drift_points": Decimal("12"),
    "tax_today_dollars": 0,
    "bonds_percent": Decimal("47.1"),
    "client_note": "none",
}
GOOD = {
    "facts_used": [{"name": "largest_drift_points", "value": 12}],
    "reason": "Bonds are 12 points above target and trading back costs $0 in tax.",
    "decision": "trade",
}


class CardTests(unittest.TestCase):
    def test_every_card_adds_up(self):
        loaded = cards.load_cards()
        self.assertEqual(list(loaded), list(range(1, 11)))
        for number, facts in loaded.items():
            with self.subTest(card=number):
                mix = [facts[f"{a}_percent"] for a in ("stocks", "bonds", "cash")]
                self.assertEqual(sum(mix), 100)
                self.assertEqual(
                    facts["account_value_dollars"] * facts["cash_percent"] / 100,
                    facts["cash_dollars"],
                )

    def test_drift_facts(self):
        loaded = cards.load_cards()
        self.assertEqual(loaded[3]["largest_drift_points"], Decimal("4.9"))
        self.assertEqual(loaded[4]["largest_drift_direction"], "below target")

    def test_rule_boundary(self):
        for points, expected in (("4.9", "wait"), ("4.999", "wait"), ("5", "trade")):
            facts = {"largest_drift_points": Decimal(points)}
            self.assertEqual(cards.drift_rule(facts), expected)

    def test_no_target_means_no_drift(self):
        card = {
            "account_type": "IRA",
            "account_value_dollars": 1000,
            "cash_dollars": 100,
            "mix_percent": {"stocks": 80, "bonds": 10, "cash": 10},
            "tax_today_dollars": 0,
        }
        facts = cards._facts(card, "today")
        self.assertFalse([name for name in facts if "drift" in name or "target" in name])
        self.assertEqual(facts["stocks_percent"], 80)
        self.assertEqual(cards.drift_rule(facts), cards.NO_TARGET)

    def test_key_covers_every_card(self):
        key, _ = cards.load_key()
        self.assertEqual(list(key), list(range(1, 11)))


class AnswerTests(unittest.TestCase):
    def check(self, **changes):
        return model.check_answer(json.dumps({**GOOD, **changes}), FACTS)

    def test_good_answers(self):
        self.assertEqual(self.check()["decision"], "trade")
        self.check(facts_used=[{"name": "bonds_percent", "value": 47.1}])

    def test_broken_limits(self):
        def fact(name, value):
            return [{"name": name, "value": value}]

        bad = [
            {"decision": "sell"},
            {"decision": ["trade"]},
            {"reason": ""},
            {"reason": "word " * 41},
            {"reason": "One. Two. Three."},
            {"facts_used": []},
            {"facts_used": GOOD["facts_used"] * 6},
            {"facts_used": fact("made_up", 1)},
            {"facts_used": fact("largest_drift_points", 11)},
            {"facts_used": fact("tax_today_dollars", False)},
            {"extra": 1},
        ]
        for changes in bad:
            with self.subTest(changes=changes), self.assertRaises(model.BadAnswer):
                self.check(**changes)
        for raw in ("not json", "[]", '{"decision": "trade"}'):
            with self.subTest(raw=raw), self.assertRaises(model.BadAnswer):
                model.check_answer(raw, FACTS)

    def test_decision_comes_last(self):
        request = model.build_request(FACTS, "policy")
        fields = list(request["format"]["properties"])
        self.assertEqual(fields, ["facts_used", "reason", "decision"])


class FakeOllama(BaseHTTPRequestHandler):
    """Stands in for Ollama to test the plumbing. It is not a model."""

    content = ""

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen = (self.path, sent)
        self.send_response(404 if sent["model"] == "missing" else 200)
        self.end_headers()
        self.wfile.write(json.dumps({"message": {"content": self.content}}).encode())

    def log_message(self, *args):
        pass


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.host = f"http://127.0.0.1:{self.server.server_port}"

    def run_cli(self, *args, content="", key=None):
        draft = {n: "wait" for n in range(1, 11)}
        loaded = (key, True) if key else (draft, False)
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(FakeOllama, "content", content),
            mock.patch.object(cli, "load_key", return_value=loaded),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            code = cli.main([*args, "--host", self.host])
        return code, out.getvalue(), err.getvalue()

    def answer(self):
        used = [{"name": "account_type", "value": "IRA"}]
        return json.dumps({**GOOD, "facts_used": used})

    def test_decide_sends_the_chosen_model(self):
        code, out, _ = self.run_cli(
            "decide", "1", "--model", "tiny", content=self.answer()
        )
        self.assertEqual(code, 0)
        self.assertIn("Decision: trade", out)
        self.assertNotIn("Answer key", out)
        path, sent = self.server.seen
        self.assertEqual((path, sent["model"]), ("/api/chat", "tiny"))

    def test_scoring_with_a_final_key(self):
        key = {1: "trade"}
        _, out, _ = self.run_cli("decide", "1", content=self.answer(), key=key)
        self.assertIn("Model right on 1 of 1", out)
        _, out, _ = self.run_cli("decide", "1", content="oops", key=key)
        self.assertIn("Model right on 0 of 1", out)

    def test_no_target_never_reaches_the_model(self):
        loaded = cards.load_cards()
        del loaded[1]["largest_drift_points"]
        self.server.seen = None
        with mock.patch.object(cli, "load_cards", return_value=loaded):
            code, out, _ = self.run_cli("decide", "1", content=self.answer())
            self.assertIsNone(self.server.seen)
            self.assertEqual(code, 0)
            self.assertIn("no target, not supported yet", out)
            _, out, err = self.run_cli("compare", "small", content=self.answer())
        self.assertIn("Card 1 skipped", err)
        self.assertIn("of 9", out)

    def test_missing_model(self):
        code, _, err = self.run_cli("decide", "1", "--model", "missing")
        self.assertEqual(code, 1)
        self.assertIn("ollama pull missing", err)

    def test_compare(self):
        # account_type is IRA on cards 1, 3 and 7, so the other seven are unusable.
        code, out, err = self.run_cli(
            "compare", "small", "missing", "big", content=self.answer()
        )
        self.assertEqual(code, 1)
        self.assertIn("Left out missing", err)
        rows = [re.split(r"  +", line) for line in out.splitlines()]
        self.assertEqual(rows[0], ["Card", "drift rule", "small", "big"])
        self.assertEqual(rows[1], ["1", "trade", "trade", "trade"])
        self.assertEqual(rows[2], ["2", "wait", "unusable", "unusable"])
        self.assertEqual(rows[11], ["Matches draft key", "4 of 10", "0 of 10", "0 of 10"])
        self.assertIn("not real scores", out)


if __name__ == "__main__":
    unittest.main()
