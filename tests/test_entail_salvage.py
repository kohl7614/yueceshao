"""tests/test_entail_salvage.py — 蕴含复核逐条挽救（提速序列 PR-C）。

线上实测（2026-12-12 服务器 trace a64e3d59dfb9）：一次体检的蕴含复核 3 次调用
全被拒——①一条 ``reason`` 为空串（整批 ``SchemaError``）；②模型把 verdict 改写成
「不相关」（枚举外）。整批作废的代价是 30 项复核全部重来（每次 LLM 调用约半分钟，
该例耗时 143 秒），且②段降级为仅规则命中＋显式标注。

修法（``parse_entailments`` 逐条挽救）：verdict 经**白名单别名**归一（只收语义
等价或更保守的映射）；``reason`` 空串补占位（该字段不进②段渲染，只过防线）；
救不回的条目丢弃、不再牵连整批。全部条目救不回时仍抛 ``SchemaError``——
让图节点的带反馈重试与「复核未完成」诚实标注照常生效。

红线：姿态禁语与文号防线**不放松**——带禁语/文号的 reason 一律丢弃该条，
不做字符串级放行。
"""

from __future__ import annotations

import json

import pytest

from gen.schema import (
    ENTAILMENT_NO,
    ENTAILMENT_UNSURE,
    ENTAILMENT_YES,
    SchemaError,
    parse_entailments,
)

ALLOWED = ("[C1]", "[C2]", "[C3]")


def _entry(verdict: str, reason: str = "描述未涉及该条款禁止的用途", citation: str = "[C1]") -> str:
    return json.dumps({"citation": citation, "verdict": verdict, "reason": reason},
                      ensure_ascii=False)


class TestSalvageableEntries:
    def test_empty_reason_filled_with_placeholder(self) -> None:
        """reason 空串 → 补占位说明，条目保留（trace 实测的失败模式①）。"""
        verdicts = parse_entailments(
            f"[{_entry(ENTAILMENT_NO, reason='')}]", allowed=ALLOWED)
        assert len(verdicts) == 1
        assert verdicts[0].verdict == ENTAILMENT_NO
        assert verdicts[0].reason.strip(), "占位 reason 必须非空"
        assert "合规" not in verdicts[0].reason and "违规" not in verdicts[0].reason

    def test_missing_reason_key_filled_too(self) -> None:
        raw = json.dumps({"citation": "[C1]", "verdict": ENTAILMENT_UNSURE}, ensure_ascii=False)
        verdicts = parse_entailments(f"[{raw}]", allowed=ALLOWED)
        assert len(verdicts) == 1 and verdicts[0].verdict == ENTAILMENT_UNSURE

    def test_verdict_alias_buxiangguan_maps_to_no(self) -> None:
        """verdict「不相关」→「不蕴含」（trace 实测的失败模式②；语义等价）。"""
        verdicts = parse_entailments(
            f"[{_entry('不相关', reason='描述与该条款禁止范围无关')}]", allowed=ALLOWED)
        assert len(verdicts) == 1 and verdicts[0].verdict == ENTAILMENT_NO

    def test_verdict_alias_uncertain_family(self) -> None:
        """「无法判断／信息不足」→「不确定」（更保守，不猜）。"""
        for alias in ("无法判断", "信息不足"):
            verdicts = parse_entailments(f"[{_entry(alias)}]", allowed=ALLOWED)
            assert verdicts[0].verdict == ENTAILMENT_UNSURE, alias

    def test_verdict_alias_xiangguan_maps_to_unsure(self) -> None:
        """「相关」语义歧义（不等于蕴含）→ 保守归为「不确定」，不进②段疑似命中。"""
        verdicts = parse_entailments(f"[{_entry('相关')}]", allowed=ALLOWED)
        assert verdicts[0].verdict == ENTAILMENT_UNSURE


class TestUnsalvageableEntries:
    def test_unmappable_verdict_dropped_others_kept(self) -> None:
        """别名表也救不回的 verdict → 丢该条，其余条目照常保留。"""
        raw = json.dumps([
            {"citation": "[C1]", "verdict": "天知道", "reason": "依据不足"},
            {"citation": "[C2]", "verdict": ENTAILMENT_NO, "reason": "无关"},
        ], ensure_ascii=False)
        verdicts = parse_entailments(raw, allowed=ALLOWED)
        assert [v.citation for v in verdicts] == ["[C2]"]

    def test_invalid_citation_dropped_others_kept(self) -> None:
        """引用标记不在白名单 → 丢该条（②段引用必须可回溯，不能修标记）。"""
        raw = json.dumps([
            {"citation": "[C9]", "verdict": ENTAILMENT_NO, "reason": "无关"},
            {"citation": "[C2]", "verdict": ENTAILMENT_YES, "reason": "落入禁止范围"},
        ], ensure_ascii=False)
        verdicts = parse_entailments(raw, allowed=ALLOWED)
        assert [v.citation for v in verdicts] == ["[C2]"]
        assert verdicts[0].verdict == ENTAILMENT_YES

    def test_non_dict_item_dropped(self) -> None:
        raw = json.dumps([
            "一段说明文字",
            {"citation": "[C1]", "verdict": "不蕴含", "reason": "无关"},
        ], ensure_ascii=False)
        verdicts = parse_entailments(raw, allowed=ALLOWED)
        assert [v.citation for v in verdicts] == ["[C1]"]

    def test_forbidden_phrase_reason_dropped_not_relaxed(self) -> None:
        """带姿态禁语的 reason → 丢条（防线不放松；sanitize 上游已兜过一次）。"""
        raw = json.dumps([
            {"citation": "[C1]", "verdict": ENTAILMENT_NO, "reason": "该项目违规使用资金"},
            {"citation": "[C2]", "verdict": ENTAILMENT_NO, "reason": "无关"},
        ], ensure_ascii=False)
        verdicts = parse_entailments(raw, allowed=ALLOWED)
        assert [v.citation for v in verdicts] == ["[C2]"]

    def test_doc_no_in_reason_dropped(self) -> None:
        """reason 出现文号字样 → 丢条（文号只能由系统注入）。"""
        raw = json.dumps([
            {"citation": "[C1]", "verdict": ENTAILMENT_NO,
             "reason": "依据粤财农〔2026〕100号第十二条"},
        ], ensure_ascii=False)
        with pytest.raises(SchemaError):
            parse_entailments(raw, allowed=ALLOWED)

    def test_all_entries_unsalvageable_raises(self) -> None:
        """全部条目救不回 → 仍抛 SchemaError（带反馈重试与诚实标注照常生效）。"""
        raw = json.dumps([
            {"citation": "[C9]", "verdict": "天知道", "reason": "……"},
        ], ensure_ascii=False)
        with pytest.raises(SchemaError):
            parse_entailments(raw, allowed=ALLOWED)


class TestStructuralFailuresUnchanged:
    def test_json_failure_still_raises(self) -> None:
        with pytest.raises(SchemaError):
            parse_entailments("不是 JSON", allowed=ALLOWED)

    def test_non_list_still_raises(self) -> None:
        with pytest.raises(SchemaError):
            parse_entailments('{"citation": "[C1]"}', allowed=ALLOWED)

    def test_valid_input_output_identical(self) -> None:
        """全部合法的输入：解析结果与旧实现逐字段一致（顺序保留）。"""
        raw = json.dumps([
            {"citation": "[C1]", "verdict": ENTAILMENT_NO, "reason": "无关"},
            {"citation": "[C2]", "verdict": ENTAILMENT_YES, "reason": "落入禁止范围"},
            {"citation": "[C3]", "verdict": ENTAILMENT_UNSURE, "reason": "用途含糊"},
        ], ensure_ascii=False)
        verdicts = parse_entailments(raw, allowed=ALLOWED)
        assert [(v.citation, v.verdict, v.reason) for v in verdicts] == [
            ("[C1]", ENTAILMENT_NO, "无关"),
            ("[C2]", ENTAILMENT_YES, "落入禁止范围"),
            ("[C3]", ENTAILMENT_UNSURE, "用途含糊"),
        ]

    def test_empty_array_still_empty(self) -> None:
        """LLM 输出空数组（无载体可复核的正常情形）→ 空元组，不报错。"""
        assert parse_entailments("[]", allowed=ALLOWED) == ()
