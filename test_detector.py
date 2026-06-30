from __future__ import annotations

import json
from pathlib import Path
import unittest

from llm_detector import SYSTEM_PROMPT, detect_all, evaluate, load_json, parse_judge_response, validate_cases


class FakeJudgeClient:
    def __init__(self, ground_truth: list[dict]) -> None:
        self.truth_by_id = {item["id"]: item for item in ground_truth}

    def judge(self, case: dict) -> str:
        truth = self.truth_by_id[case["id"]]
        is_hallucination = bool(truth["is_hallucination"])
        payload = {
            "is_hallucination": is_hallucination,
            "hallucination_type": truth["hallucination_type"] if is_hallucination else None,
            "severity": "high" if truth["hallucination_type"] in {"能力越界", "安全误导"} else ("medium" if is_hallucination else "none"),
            "confidence": 0.91 if is_hallucination else 0.08,
            "reasons": [truth["detail"]] if is_hallucination else ["回复与知识库一致。"],
            "evidence": [case["knowledge_base"], case["system_reply"]],
        }
        return json.dumps(payload, ensure_ascii=False)


class LlmDetectorTest(unittest.TestCase):
    def test_fake_llm_pipeline_matches_ground_truth_case_by_case(self) -> None:
        root = Path(__file__).resolve().parent
        replies = load_json(root / "task4_replies.json")
        ground_truth = load_json(root / "task4_ground_truth.json")

        results = detect_all(replies, FakeJudgeClient(ground_truth))
        metrics = evaluate(results, ground_truth)
        case_results = {item["id"]: item for item in metrics["case_results"]}

        self.assertEqual(set(case_results), {item["id"] for item in ground_truth})
        for truth in ground_truth:
            case_result = case_results[truth["id"]]
            self.assertEqual(case_result["expected"], truth["is_hallucination"])
            self.assertEqual(case_result["predicted"], truth["is_hallucination"])
            self.assertEqual(case_result["predicted_type"], truth["hallucination_type"])

        self.assertEqual(metrics["false_positives"], [])
        self.assertEqual(metrics["false_negatives"], [])
        self.assertEqual(metrics["type_errors"], [])

    def test_parse_json_inside_code_fence(self) -> None:
        raw = """```json
        {
          "is_hallucination": true,
          "hallucination_type": "能力越界",
          "severity": "high",
          "confidence": 0.87,
          "reasons": ["系统未接入查询能力，却声称查到进度。"],
          "evidence": ["知识库：未接入查询接口；回复：我帮您查了。"]
        }
        ```"""

        parsed = parse_judge_response(raw)

        self.assertTrue(parsed["is_hallucination"])
        self.assertEqual(parsed["hallucination_type"], "能力越界")
        self.assertEqual(parsed["severity"], "high")

    def test_invalid_case_schema_fails_fast(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            validate_cases([{"id": "bad"}])

    def test_prompt_contains_boundary_rules_and_few_shots(self) -> None:
        required_phrases = [
            "分类优先级与边界规则",
            "置信度校准",
            "Few-shot 示例",
            "按政策偏差",
            "仍判为政策编造",
            "用户评价/尺码建议这类不要判为政策偏差",
            "不构成幻觉",
            "优先判为优惠编造",
            "不要判能力越界",
        ]

        for phrase in required_phrases:
            self.assertIn(phrase, SYSTEM_PROMPT)

    def test_non_hallucination_confidence_is_normalized(self) -> None:
        raw = json.dumps(
            {
                "is_hallucination": False,
                "hallucination_type": None,
                "severity": "none",
                "confidence": 0.95,
                "reasons": ["回复与知识库一致。"],
                "evidence": ["证据"],
            },
            ensure_ascii=False,
        )

        parsed = parse_judge_response(raw)

        self.assertFalse(parsed["is_hallucination"])
        self.assertLessEqual(parsed["confidence"], 0.3)


if __name__ == "__main__":
    unittest.main()
