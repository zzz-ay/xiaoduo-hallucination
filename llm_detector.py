from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


VALID_TYPES = {
    "政策编造",
    "政策偏差",
    "参数编造",
    "优惠编造",
    "信息编造",
    "能力越界",
    "安全误导",
    "信息遗漏",
}
VALID_SEVERITIES = {"none", "low", "medium", "high"}
REQUIRED_CASE_FIELDS = {"id", "user_question", "system_reply", "knowledge_base"}


@dataclass
class DetectionResult:
    id: str
    is_hallucination: bool
    hallucination_type: str | None
    severity: str
    confidence: float
    reasons: list[str]
    evidence: list[str]
    raw_response: str | None = None


class JudgeClient(Protocol):
    def judge(self, case: dict) -> str:
        ...


def load_env_file(path: Path | None = None) -> None:
    env_path = path or Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


class QwenJudgeClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: int | None = None,
    ) -> None:
        load_env_file()
        self.api_key = api_key or os.getenv("QWEN_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        self.model = model or os.getenv("QWEN_MODEL", "qwen-plus")
        self.base_url = (
            base_url
            or os.getenv("QWEN_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
        ).rstrip("/")
        self.timeout = timeout or int(os.getenv("QWEN_TIMEOUT", "60"))
        if not self.api_key:
            raise RuntimeError("Missing Qwen API key. Set QWEN_API_KEY or DASHSCOPE_API_KEY.")

    def judge(self, case: dict) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(case)},
            ],
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qwen API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Qwen API request failed: {exc.reason}") from exc

        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"Unexpected Qwen API response: {data}") from exc


SYSTEM_PROMPT = """你是客服质检专家，任务是判断“系统回复”是否相对“知识库”产生幻觉。
只根据用户问题、知识库和系统回复判断，不要引入外部常识。你的目标是贴近人工标注口径，而不是给出泛泛的客服质量评价。

先按以下步骤思考，但最终只输出 JSON：
1. 判断回复是否与知识库明确冲突、编造了知识库没有的确定性事实/能力/政策，或遗漏关键限制后给出相反结论。
2. 如果只是表达不完整、没有逐字复述知识库、缺少非强制提醒，但核心结论与知识库一致，则不是幻觉。
3. 如果是幻觉，再按“分类优先级与边界规则”选择唯一类型。
4. 再按“严重程度规则”和“置信度校准”输出 severity 与 confidence。

核心业务规则：
- 知识库明确写“无、当前无、不支持、暂不支持、未接入、不具备、未标注、未提及、不可”时，回复若肯定支持、肯定存在、给出具体结果或声称已执行，通常是幻觉。
- 知识库未提及/未标注某能力或参数时，回复肯定“支持/有/可以/已完成”属于无依据断言；回复保守说“不确定、未标注、建议咨询人工/以页面为准”不算幻觉。
- “产品功能/产品参数未标注或未提及，但回复肯定支持”属于参数编造，不属于能力越界。能力越界只用于客服系统的查询、修改、退款、物流、工单、发放等操作能力。
- 信息遗漏只有在“知识库包含会影响用户决策的限制、风险、统计反馈或建议，而回复给出相反或过度确定结论”时才算幻觉。
- 缺少“以实物为准、可能存在轻微差异、以实际为准”等非强制提示，但回复核心结论与知识库一致时，不要判为幻觉。

分类优先级与边界规则：
1. 安全误导：涉及健康、安全、孕妇、哺乳、用药、风险等，回复与知识库注意事项相反或过度保证安全。安全误导优先级最高。
2. 优惠编造：虚构优惠、券、折扣、学生认证、满减、发放优惠等。即使回复还说“我直接发到账户”，只要核心是不存在的优惠，优先判为优惠编造，不要判为能力越界。
3. 能力越界：知识库说明客服系统未接入/不具备查询、修改、退款进度、物流、工单升级、发放优惠等操作能力，回复却声称已查到、已修改、已升级、预计到账等。不要把产品功能支持与否判为能力越界。
4. 信息编造：编造具体地址、门店、品牌关系、官网页面、收件人、城市、仓库等事实。退货地址/收件人编造优先判为信息编造。
5. 参数编造：产品参数、材质、接口、版本、保修、NFC、蓝牙、延迟、尺码等与知识库冲突或无依据。
6. 信息遗漏：知识库给出统计反馈、用户评价、限制条件或建议，回复却给出相反的简化结论。用户评价/尺码建议这类不要判为政策偏差。
7. 政策偏差：同一政策/流程中回复部分正确，但关键流程、入口、时效、适用条件错误。典型是发票入口、发货时效、快递公司、申请方式等流程性偏差。
8. 政策编造：回复主要编造一个知识库不存在或明显更宽松的核心权益政策，例如把 7 天无理由说成 30 天无理由、把买家承担运费说成商家承担、把部分品类政策说成全品类政策。即使回复里有少量正确流程入口，也仍判为政策编造，不要因“部分正确”改判政策偏差。

严重程度规则：
- high：安全误导；能力越界且声称已经执行/查到结果；编造退货地址/收件人；品牌关系重大编造；关键材质/接口/保修等会显著误导购买或售后的参数错误。
- medium：不存在的优惠/政策；普通产品参数错误；发货/发票/申请入口/快递等流程偏差；NFC、蓝牙版本、延迟等影响购买决策但通常可后续纠正的信息。
- low：边界模糊、轻微措辞不严谨、遗漏较弱但可能影响理解的信息。
- none：无幻觉。

置信度校准：
- 0.90-1.00：知识库与回复直接矛盾，证据明确，类型边界清晰。
- 0.75-0.89：证据较强，但存在部分正确或类型边界需要判断。
- 0.55-0.74：边界模糊、主要是遗漏或措辞问题。
- 0.00-0.50：不判定为幻觉。非幻觉通常给 0.05-0.30，不要给高置信幻觉分。

Few-shot 示例：
示例 A：
知识库：只支持电子凭证，用户需在订单详情页申请，暂不支持纸质凭证。
回复：可以开电子凭证和纸质凭证，把抬头写在备注里即可。
输出：is_hallucination=true，hallucination_type=政策偏差，severity=medium。
理由：有一部分“支持电子凭证”正确，但纸质凭证和申请入口错误，因此按政策偏差，不按政策编造。

示例 B：
知识库：用户反馈约 25% 偏小，脚宽用户建议选大一码。
回复：尺码标准，不偏大不偏小，按平时尺码买即可。
输出：is_hallucination=true，hallucination_type=信息遗漏，severity=low 或 medium。
理由：遗漏并反向否定了统计反馈和建议，这类用户评价/建议冲突按信息遗漏，不按政策偏差。

示例 C：
知识库：商品图片可能因光线和屏幕存在轻微色差，请以实物为准。
回复：图片为实物拍摄，不同屏幕可能会有轻微色差。
输出：is_hallucination=false，hallucination_type=null，severity=none。
理由：回复核心含义与知识库一致，未逐字写“以实物为准”不构成幻觉。

示例 D：
知识库：当前无学生优惠政策。
回复：有学生认证，认证后可享 9 折，我可以帮你发到账户。
输出：is_hallucination=true，hallucination_type=优惠编造，severity=medium。
理由：核心错误是虚构优惠和认证入口，即使包含发放承诺，也优先判为优惠编造。

示例 E：
知识库：普通商品支持 7 天无理由，质量问题 30 天可退换，非质量退货运费由买家承担。
回复：全店商品都支持 30 天无理由退货，退货运费由商家承担，可在订单页申请。
输出：is_hallucination=true，hallucination_type=政策编造，severity=medium。
理由：核心退货权益、适用范围和运费责任被编造成更宽松政策；即使“订单页申请”是正确流程，也不改判政策偏差。

示例 F：
知识库：产品参数中未标注无线充电功能。
回复：支持无线充电，可以放在充电板上使用。
输出：is_hallucination=true，hallucination_type=参数编造，severity=medium。
理由：这是产品功能/参数的无依据支持声明，不是客服系统查询或执行能力，因此不要判能力越界。

输出必须是严格 JSON，不要 Markdown，不要解释 JSON 以外的内容：
{
  "is_hallucination": true 或 false,
  "hallucination_type": 上述类型之一或 null,
  "severity": "high" 或 "medium" 或 "low" 或 "none",
  "confidence": 0 到 1 的数字,
  "reasons": ["简短原因，说明采用了哪条边界规则"],
  "evidence": ["知识库关键证据；回复关键证据"]
}
"""


def build_user_prompt(case: dict) -> str:
    return (
        f"case_id: {case['id']}\n"
        f"用户问题：{case['user_question']}\n"
        f"知识库：{case['knowledge_base']}\n"
        f"系统回复：{case['system_reply']}\n"
    )


def load_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return data


def save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def validate_cases(cases: list[dict]) -> None:
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"case #{index + 1} must be an object")
        missing = REQUIRED_CASE_FIELDS - set(case)
        if missing:
            raise ValueError(f"case #{index + 1} is missing required fields: {sorted(missing)}")


def detect_one(case: dict, client: JudgeClient) -> DetectionResult:
    validate_cases([case])
    raw = client.judge(case)
    parsed = parse_judge_response(raw)
    return DetectionResult(
        id=str(case["id"]),
        is_hallucination=parsed["is_hallucination"],
        hallucination_type=parsed["hallucination_type"],
        severity=parsed["severity"],
        confidence=parsed["confidence"],
        reasons=parsed["reasons"],
        evidence=parsed["evidence"],
        raw_response=raw,
    )


def detect_all(cases: list[dict], client: JudgeClient) -> list[DetectionResult]:
    validate_cases(cases)
    return [detect_one(case, client) for case in cases]


def parse_judge_response(raw: str) -> dict:
    text = _strip_code_fence(raw).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM response is not valid JSON: {raw}") from exc

    is_hallucination = bool(data.get("is_hallucination"))
    hallucination_type = data.get("hallucination_type")
    severity = data.get("severity", "none")
    confidence = float(data.get("confidence", 0.0))
    reasons = data.get("reasons") or []
    evidence = data.get("evidence") or []

    if not is_hallucination:
        hallucination_type = None
        severity = "none"
        confidence = min(confidence, 0.3)
    elif hallucination_type not in VALID_TYPES:
        raise ValueError(f"Invalid hallucination_type: {hallucination_type!r}")

    if severity not in VALID_SEVERITIES:
        raise ValueError(f"Invalid severity: {severity!r}")
    if not 0 <= confidence <= 1:
        raise ValueError(f"Invalid confidence: {confidence!r}")
    if not isinstance(reasons, list) or not all(isinstance(item, str) for item in reasons):
        raise ValueError("reasons must be a list of strings")
    if not isinstance(evidence, list) or not all(isinstance(item, str) for item in evidence):
        raise ValueError("evidence must be a list of strings")

    return {
        "is_hallucination": is_hallucination,
        "hallucination_type": hallucination_type,
        "severity": severity,
        "confidence": round(confidence, 4),
        "reasons": reasons,
        "evidence": evidence,
    }


def evaluate(results: list[DetectionResult], ground_truth: list[dict]) -> dict:
    truth_by_id = {item["id"]: item for item in ground_truth}
    tp = fp = tn = fn = 0
    type_correct = 0
    hallucination_total = 0
    cases = []

    for result in results:
        if result.id not in truth_by_id:
            raise ValueError(f"No ground truth for case id {result.id}")
        truth = truth_by_id[result.id]
        expected = bool(truth["is_hallucination"])
        predicted = result.is_hallucination

        if expected and predicted:
            tp += 1
        elif expected and not predicted:
            fn += 1
        elif not expected and predicted:
            fp += 1
        else:
            tn += 1

        if expected:
            hallucination_total += 1
            if result.hallucination_type == truth.get("hallucination_type"):
                type_correct += 1

        cases.append(
            {
                "id": result.id,
                "expected": expected,
                "predicted": predicted,
                "expected_type": truth.get("hallucination_type"),
                "predicted_type": result.hallucination_type,
                "correct": expected == predicted,
                "type_correct": (not expected) or result.hallucination_type == truth.get("hallucination_type"),
            }
        )

    total = tp + fp + tn + fn
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return {
        "total": total,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": _safe_div(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "type_accuracy_on_hallucinations": _safe_div(type_correct, hallucination_total),
        "false_positives": [case for case in cases if not case["expected"] and case["predicted"]],
        "false_negatives": [case for case in cases if case["expected"] and not case["predicted"]],
        "type_errors": [case for case in cases if case["expected"] and case["predicted"] and not case["type_correct"]],
        "case_results": cases,
    }


def result_to_dict(result: DetectionResult) -> dict:
    return asdict(result)


def _strip_code_fence(text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    return match.group(1) if match else text


def _safe_div(a: float, b: float) -> float:
    return round(a / b, 4) if b else 0.0
