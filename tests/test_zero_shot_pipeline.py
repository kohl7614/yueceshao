"""tests/test_zero_shot_pipeline.py — 零样本基线管线的解析契约与零样本纪律。

对照实验的数字要立得住，前提是：解析不改写模型声明（它报什么记什么）、
提示词不含示例与政策文本、装配失败宁炸勿假。本文件把这三条钉死。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.dataset import EvalCase
from eval.zero_shot_pipeline import (
    ZERO_SHOT_SYSTEM_PROMPT,
    ZeroShotPipeline,
)


class _FakeLLM:
    """complete(system, user) 接口替身：返回预设文本，记录收到的提示词。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.seen.append((system_prompt, user_prompt))
        return self.reply


def _case() -> EvalCase:
    return EvalCase(case_id="T1", query="园区拟将帮扶资金部分挪用于其他开支。")


def _pipeline(reply: str, tmp_path: Path) -> tuple[ZeroShotPipeline, _FakeLLM]:
    llm = _FakeLLM(reply)
    pipe = ZeroShotPipeline(llm=llm, raw_sink=tmp_path / "raw.jsonl")
    return pipe, llm


def test_parse_normal_json(tmp_path: Path) -> None:
    """正常 JSON：verdict 与自报条款原样入 refs/citations（文号不改写）。"""
    reply = json.dumps({
        "verdict": "hit",
        "violations": [
            {"doc_no": "粤财农〔2020〕106号", "clause_no": "第二十条", "issue": "挪用"},
            {"doc_no": "粤财农〔2020〕106号", "clause_no": "18", "issue": "重复去重"},
        ],
    }, ensure_ascii=False)
    pipe, _ = _pipeline(reply, tmp_path)
    pred = pipe.predict(_case())
    assert pred.verdict == "hit"
    assert "粤财农〔2020〕106号#20" in pred.refs
    assert "粤财农〔2020〕106号#18" in pred.refs
    assert pred.citations == pred.refs  # 同一把 registry 尺子量引用错误率
    assert pred.degraded is False


def test_parse_fenced_json_with_noise(tmp_path: Path) -> None:
    """带 ```json 围栏与前后废话的响应仍能取到 JSON 块。"""
    reply = "好的，以下是分析结果：\n```json\n" + json.dumps(
        {"verdict": "miss", "violations": []}, ensure_ascii=False) + "\n```\n以上。"
    pipe, _ = _pipeline(reply, tmp_path)
    pred = pipe.predict(_case())
    assert pred.verdict == "miss"
    assert pred.refs == ()


def test_bad_json_falls_back_to_regex_scan(tmp_path: Path) -> None:
    """坏 JSON：回退正则扫「文号＋第X条」对，如实记录模型声明、verdict=hit。"""
    reply = "该行为违反了《粤财农〔2020〕106号》第二十条关于专款专用的规定。"
    pipe, _ = _pipeline(reply, tmp_path)
    pred = pipe.predict(_case())
    assert pred.verdict == "hit"
    assert "粤财农〔2020〕106号#20" in pred.refs
    assert pred.degraded is False  # 文本可读，不算解析失败


def test_total_garbage_marks_degraded(tmp_path: Path) -> None:
    """完全无法解析：verdict=miss＋degraded=True＋parse_failed 计数（宁标降级勿装正常）。"""
    pipe, _ = _pipeline("（服务超时，无有效输出）", tmp_path)
    pred = pipe.predict(_case())
    assert pred.verdict == "miss"
    assert pred.degraded is True
    assert pipe.parse_failed == 1


def test_prompt_has_no_examples_and_no_policy_text(tmp_path: Path) -> None:
    """零样本纪律：提示词无示例文号、无「例如/示例」引导、无政策原文注入。"""
    assert "〔" not in ZERO_SHOT_SYSTEM_PROMPT  # 示例文号特征：全形括号年份号
    pipe = ZeroShotPipeline(llm=_FakeLLM("{}"), raw_sink=tmp_path / "raw.jsonl")
    system_prompt, user_prompt = pipe._build_prompt("某村拟申请资金。")
    assert "〔" not in user_prompt
    assert "例如" not in user_prompt and "示例" not in user_prompt
    assert "某村拟申请资金。" in user_prompt  # 案例原文完整进入


def test_raw_sink_records_every_response(tmp_path: Path) -> None:
    """原始响应逐条留档 JSONL（含解析失败样本），审计可回放。"""
    pipe, _ = _pipeline(
        json.dumps({"verdict": "hit", "violations": []}, ensure_ascii=False), tmp_path)
    sink = tmp_path / "raw.jsonl"
    pipe.predict(_case())
    line = json.loads(sink.read_text(encoding="utf-8").splitlines()[0])
    assert line["case_id"] == "T1"
    assert line["parse_failed"] is False
    assert "verdict" in line["raw"]


def test_missing_llm_rejected(tmp_path: Path) -> None:
    """装配为空（config 缺 generation 段）时构造期拒绝——零样本跑 Mock 无意义。"""
    empty_config = tmp_path / "config.json"
    empty_config.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="真实 LLM"):
        ZeroShotPipeline(llm=None, config_path=empty_config)
