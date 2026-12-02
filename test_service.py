"""Exercise the HTTP and model contracts without downloading weights or sending live requests."""

import json
import unittest

import httpx
from fastapi.testclient import TestClient
from openai import OpenAI

from rag_eval import calibrate, summarize
from service import DeepSeekGenerator, create_app

HIT = {"id": "note1", "title": "Testing", "text": "Fixtures can isolate dependencies.",
       "score": 0.9, "source": "data/knowledge.jsonl#note1"}


class FixedRetriever:
    def __init__(self, score):
        self.score = score

    def rank_many(self, questions):
        return [[dict(HIT, score=self.score)] for _ in questions]


class EvidenceServiceTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.score = FixedRetriever(0.9)
        self.answer = {"answer": "Use an isolated fixture [note1].", "source_ids": ["note1"]}
        self.status = 200

        def upstream(request):
            self.calls.append(json.loads(request.content))
            if self.status != 200:
                return httpx.Response(self.status, json={"error": {"message": "mock upstream error"}})
            envelope = {"id": "local-mock", "created": 1, "object": "chat.completion", "model": "mock-model",
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": json.dumps(self.answer)}}]}
            return httpx.Response(200, json=envelope)

        self.sdk = OpenAI(api_key="mock-only", base_url="https://offline.invalid",
                          http_client=httpx.Client(transport=httpx.MockTransport(upstream)), max_retries=0)
        self.api = TestClient(create_app(self.score, 0.7, DeepSeekGenerator(self.sdk, "mock-model")))
        self.addCleanup(self.api.close)
        self.addCleanup(self.sdk.close)

    def ask(self):
        return self.api.post("/ask", json={"question": "How do I isolate dependencies?"})

    def test_cited_answer_from_adapter(self):
        response = self.ask()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["citations"], [HIT])
        self.assertEqual(response.json()["answer"], self.answer["answer"])
        self.assertEqual(len(self.calls), 1)
        user_message = json.loads(self.calls[0]["messages"][1]["content"])
        self.assertEqual(user_message["evidence"][0]["id"], "note1")
        self.assertEqual(user_message["evidence"][0]["text"], HIT["text"])

    def test_threshold_stops_generation(self):
        self.score.score = 0.69
        self.assertEqual(self.ask().json()["status"], "insufficient_evidence")
        self.assertEqual(self.calls, [])

    def test_blank_question(self):
        self.assertEqual(self.api.post("/ask", json={"question": "  "}).status_code, 422)
        self.assertEqual(self.calls, [])

    def test_unknown_citation(self):
        self.answer = {"answer": "Use this [external].", "source_ids": ["external"]}
        self.assertEqual(self.ask().status_code, 502)

    def test_inline_and_structured_ids_must_match(self):
        self.answer = {"answer": "Use a fixture.", "source_ids": ["note1"]}
        self.assertEqual(self.ask().status_code, 502)

    def test_model_can_abstain(self):
        self.answer = {"answer": "", "source_ids": []}
        self.assertEqual(self.ask().json()["status"], "insufficient_evidence")

    def test_upstream_error(self):
        self.status = 500
        self.assertEqual(self.ask().status_code, 502)

    def test_retrieval_metrics(self):
        rows = [
            {"kind": "direct", "expected_id": "a", "top_ids": ["a","b","c"], "accepted": True},
            {"kind": "paraphrase", "expected_id": "a", "top_ids": ["b","a","c"], "accepted": False},
            {"kind": "unanswerable", "expected_id": None, "top_ids": ["a","b","c"], "accepted": False},
        ]
        metrics = summarize(rows)
        self.assertEqual(metrics["answerable"]["mrr_at_3"], 0.75)
        self.assertEqual(metrics["answerable"]["recall_at_3"], 1.0)
        self.assertEqual(metrics["answerable"]["top1_hit_with_gate"], 1)
        self.assertEqual(metrics["unanswerable"]["rejected"], 1)

    def test_calibration_uses_known_labels_only(self):
        threshold, score = calibrate([{"expected_id": "a", "first_score": 0.8},
                                       {"expected_id": None, "first_score": 0.4}])
        self.assertAlmostEqual(threshold, 0.6)
        self.assertEqual(score, 1.0)


if __name__ == "__main__":
    unittest.main()
