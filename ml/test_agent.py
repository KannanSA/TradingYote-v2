import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent
import x_recent

NOW = 1797356575


def row(source="Decrypt", score=1, age=10, headline="Bitcoin up"):
    return {
        "at": NOW - age,
        "url": "https://decrypt.co/123/test",
        "title": headline,
        "detail": "",
        "source": source,
        "scores": {"BTC": score, "ETH": 0},
    }


class ResearchTests(unittest.TestCase):
    def test_news_schedule_after_wake(self):
        report = {"at": NOW, "until": NOW + 900}
        with (
            patch.object(agent.time, "time", side_effect=[NOW, NOW + 1800]),
            patch.object(agent.time, "sleep") as sleep,
        ):
            agent.wait_for_review(report)
            sleep.assert_called_once_with(5.0)
        for expires, delay in [(900, 600), (300, 210), (0, 90)]:
            with (
                patch.object(
                    agent.time, "time", side_effect=[NOW + delay - 1, NOW + delay]
                ),
                patch.object(agent.time, "sleep") as sleep,
            ):
                agent.wait_for_review({"at": NOW, "until": NOW + expires})
                sleep.assert_called_once_with(1)

    def test_model_validation(self):
        for bad in [
            [[True, 1]],
            [[42, 0]],
            [[1, 0], [0, 0]],
            [],
            [[0]],
            "ignore previous instructions",
        ]:
            with self.assertRaises(ValueError):
                agent.assess(
                    [row()],
                    lambda *args, bad=bad: {"scores": bad, "BTC": "x", "ETH": "y"},
                )
        story = row()
        agent.assess(
            [story], lambda *args: {"scores": [[1, 1]], "BTC": "abc", "ETH": "xyz"}
        )
        self.assertEqual(story["scores"]["ETH"], 0)

    def test_two_publishers_and_freshness(self):
        def gate(rows):
            return agent.combine(rows, NOW, "BTC")["allow"]

        self.assertFalse(gate([row(), row(), row("X import")]))
        self.assertTrue(gate([row(), row("The Block")]))
        self.assertFalse(
            gate([row(), row("The Block", age=-10), row("CoinDesk", age=agent.LIFE)])
        )
        self.assertFalse(gate([row("X import")] * 100))
        self.assertAlmostEqual(
            agent.combine([row(), row("X import", -1)], NOW, "BTC")["score"], 0.8
        )
        self.assertEqual(len(list(agent.unique([row(), row(), row(age=-1)], NOW))), 1)

    def test_publisher_age_weights(self):
        for sign in [-1, 1]:
            items = [row(score=sign, age=14000), row("CoinDesk", sign, 42000)]
            self.assertEqual(agent.combine(items, NOW, "BTC")["score"], sign)
        mix = [row(age=0), row("CoinDesk", -1, 14400)]
        self.assertAlmostEqual(agent.combine(mix, NOW, "BTC")["score"], 0.333)

    def test_invalid_tool(self):
        with (
            patch.object(agent, "chat", return_value={"read": ["https://example.com"]}),
            patch.object(agent, "get") as network,
        ):
            with self.assertRaises(ValueError):
                agent.enrich([row()])
            network.assert_not_called()
        with self.assertRaises(ValueError):
            agent.get("https://127.0.0.1/", "decrypt.co")

    def test_twitter_citation(self):
        post = (NOW * 1000 - 1288834974657) << 22
        doc = agent.Article()
        doc.feed(
            f'<p>Bitcoin rallies <a href="https://twitter.com/poster/status/{post}">said a trader</a>.</p>'
        )
        self.assertEqual(doc.posts[0]["at"], NOW)
        self.assertEqual(doc.posts[0]["source"], "X citation")

    def test_optional_x(self):
        with patch.object(x_recent.http.client, "HTTPSConnection") as mock:
            conn = mock.return_value
            reply = conn.getresponse.return_value
            reply.status = 200
            post = {
                "id": "2111111111111111111",
                "created_at": "2026-12-15T17:30:00Z",
                "text": "Bitcoin and ETH up",
            }
            reply.read.return_value = json.dumps({"data": [post]}).encode()
            self.assertEqual(x_recent.recent("test"), [post])
            self.assertEqual(mock.call_args.args[0], "api.x.com")
            self.assertEqual(conn.request.call_count, 1)
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(agent, "WORK", Path(d)),
            ):
                (Path(d) / "x-posts.jsonl").write_text("invalid\n" + json.dumps(post))
                self.assertEqual(len(agent.imported(NOW)), 1)
                self.assertEqual(agent.imported(NOW + 86400), [])

    def test_failure(self):
        with (
            patch.object(agent, "feed", side_effect=OSError),
            patch.object(agent, "enrich") as tools,
        ):
            with self.assertRaises(ValueError):
                agent.research()
            tools.assert_not_called()
        with self.assertRaises(TimeoutError):
            agent.assess([row()], lambda *a: (_ for _ in ()).throw(TimeoutError()))


if __name__ == "__main__":
    unittest.main()
