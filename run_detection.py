from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

from llm_detector import QwenJudgeClient, detect_all, evaluate, load_env_file, load_json, result_to_dict, save_json


def main() -> None:
    project_root = Path(__file__).resolve().parent
    load_env_file(project_root / ".env")

    parser = argparse.ArgumentParser(description="Detect hallucinated customer-service replies.")
    parser.add_argument("--replies", default="task4_replies.json", help="Path to reply cases JSON.")
    parser.add_argument("--ground-truth", default="task4_ground_truth.json", help="Path to labeled JSON.")
    parser.add_argument("--out-dir", default="outputs", help="Directory for generated reports.")
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", "qwen-plus"), help="Qwen model name.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
        help="OpenAI-compatible Qwen chat completions endpoint.",
    )
    parser.add_argument("--timeout", type=int, default=int(os.getenv("QWEN_TIMEOUT", "60")), help="Qwen API timeout in seconds.")
    args = parser.parse_args()

    replies_path = _resolve_path(args.replies, project_root)
    ground_truth_path = _resolve_path(args.ground_truth, project_root)
    out_dir = _resolve_path(args.out_dir, project_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    replies = load_json(replies_path)
    ground_truth = load_json(ground_truth_path)
    try:
        client = QwenJudgeClient(model=args.model, base_url=args.base_url, timeout=args.timeout)
        results = detect_all(replies, client)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    metrics = evaluate(results, ground_truth)

    result_dicts = [result_to_dict(result) for result in results]
    save_json(out_dir / "detection_results.json", result_dicts)
    save_json(out_dir / "metrics.json", metrics)
    write_csv(out_dir / "detection_results.csv", result_dicts)
    write_report(out_dir / "report.md", result_dicts, metrics)

    print("Qwen hallucination detection complete")
    print(f"model: {args.model}")
    print(f"cases: {metrics['total']}")
    print(f"accuracy: {metrics['accuracy']:.2%}")
    print(f"precision: {metrics['precision']:.2%}")
    print(f"recall: {metrics['recall']:.2%}")
    print(f"f1: {metrics['f1']:.2%}")
    print(f"type accuracy: {metrics['type_accuracy_on_hallucinations']:.2%}")
    print(f"report: {out_dir / 'report.md'}")


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "id",
        "is_hallucination",
        "hallucination_type",
        "severity",
        "confidence",
        "reasons",
        "evidence",
        "raw_response",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "reasons": json.dumps(row["reasons"], ensure_ascii=False),
                    "evidence": json.dumps(row["evidence"], ensure_ascii=False),
                }
            )


def write_report(path: Path, results: list[dict], metrics: dict) -> None:
    hallucinations = [row for row in results if row["is_hallucination"]]
    type_counts = Counter(row["hallucination_type"] for row in hallucinations)
    severity_counts = Counter(row["severity"] for row in hallucinations)
    cm = metrics["confusion_matrix"]
    high_risk = sorted(hallucinations, key=lambda row: (-row["confidence"], row["id"]))[:3]

    lines = [
        "# 客服回复幻觉检测报告",
        "",
        "## 总览",
        "",
        f"- 样本数：{metrics['total']}",
        f"- 准确率：{metrics['accuracy']:.2%}",
        f"- 精确率：{metrics['precision']:.2%}",
        f"- 召回率：{metrics['recall']:.2%}",
        f"- F1：{metrics['f1']:.2%}",
        f"- 幻觉类型识别准确率：{metrics['type_accuracy_on_hallucinations']:.2%}",
        f"- 混淆矩阵：TP={cm['tp']}，FP={cm['fp']}，TN={cm['tn']}，FN={cm['fn']}",
        f"- 漏检 case：{_format_case_ids(metrics['false_negatives'])}",
        f"- 误报 case：{_format_case_ids(metrics['false_positives'])}",
        f"- 类型误判 case：{_format_case_ids(metrics['type_errors'])}",
        "",
        "## 检测方法",
        "",
        "- 主检测器使用 Qwen API 作为 LLM judge，不再依赖本地关键词规则。",
        "- Prompt 要求模型只基于用户问题、知识库和系统回复判断，不引入外部常识。",
        "- Prompt 内置分类优先级、分类边界、严重程度规则、置信度校准和 few-shot 示例。",
        "- 对政策编造/政策偏差、信息遗漏/政策偏差、产品参数/能力越界、非强制提示遗漏等易混边界做了显式约束。",
        "- 输出被约束为 JSON，包括是否幻觉、幻觉类型、严重程度、置信度、原因和证据。",
        "- 非幻觉结果的 confidence 会归一化到较低区间，避免把“判断确定性”误当成“幻觉风险”。",
        "- 本地代码只负责输入校验、API 调用、JSON 解析、指标计算和报告生成。",
        "",
        "## 类型分布",
        "",
    ]

    for label, count in sorted(type_counts.items(), key=lambda item: (-item[1], item[0] or "")):
        lines.append(f"- {label}：{count}")

    lines.extend(["", "## 严重程度分布", ""])
    for label in ["high", "medium", "low"]:
        lines.append(f"- {label}：{severity_counts.get(label, 0)}")

    lines.extend(["", "## 最典型 3 条 Case", ""])
    for row in high_risk:
        lines.extend(
            [
                f"### {row['id']}｜{row['hallucination_type']}｜{row['severity']}｜confidence={row['confidence']}",
                "",
                f"- 判定原因：{'；'.join(row['reasons'])}",
                f"- 证据：{'；'.join(row['evidence'])}",
                "",
            ]
        )

    lines.extend(["", "## 误判分析", ""])
    if metrics["false_negatives"] or metrics["false_positives"] or metrics["type_errors"]:
        for case in metrics["false_negatives"]:
            lines.append(f"- 漏检 {case['id']}：期望 {case['expected_type']}，模型判定为非幻觉。")
        for case in metrics["false_positives"]:
            lines.append(f"- 误报 {case['id']}：人工标注为非幻觉，模型判定为 {case['predicted_type']}。")
        for case in metrics["type_errors"]:
            lines.append(f"- 类型误判 {case['id']}：期望 {case['expected_type']}，模型判定为 {case['predicted_type']}。")
    else:
        lines.append("- 当前评估集中未出现漏检、误报或类型误判。真实业务中仍需关注边界样本。")

    lines.extend(
        [
            "## 局限性与改进方向",
            "",
            "- LLM judge 的稳定性依赖模型版本、prompt 和 temperature 设置，线上使用应固定模型并保留原始响应。",
            "- 对“未标注是否等于不支持”的边界需要业务侧确认，例如 NFC 未标注时是否允许保守回答。",
            "- 对高风险 case 建议保留人工复核，不应只凭一次模型调用自动处罚或自动下线回复。",
            "- 可增加人工复核闭环，把误报/漏报样本沉淀为新的规则或少样本提示词。",
        ]
    )

    path.write_text("\n".join(lines), encoding="utf-8")


def _resolve_path(value: str, project_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _format_case_ids(cases: list[dict]) -> str:
    return "无" if not cases else "、".join(case["id"] for case in cases)


if __name__ == "__main__":
    main()
