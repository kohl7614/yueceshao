"""app/graph.py — LangGraph 编排（A12 定稿 + 方向4：真 LLM 蕴含复核 + 图级重试边）。

编排拓扑（与 README 架构图一致）：

    parse → [retrieve ‖ rule_scan]（并行）→ entail → generate → validate ─┐
                                              ┌────────────────────────────┘
                                              └─（校验失败且 attempts≤2 回 generate）
                                                 （通过 / 耗尽 → render → END）

- 节点＝已合并模块的真实调用（gen.schema 解析防线／gen.citation 查表与置信／
  gen.validator 四类校验＋降级＋render 免责声明——**无一是 mock**）；
  外部依赖（检索命中／LLM 输出／规则命中）经 :class:`OrchestrationComponents`
  回调注入——骨架阶段为夹具，真实适配器实现同一组回调即完成替换；
- 方向4（feat/langgraph-entail-retry）两处升级：
  1. entail 节点从拓扑占位改为真节点——调 ``entail_review`` 得 LLM 蕴含 JSON，
     经 ``parse_entailments`` 解析后把「蕴含」项转成 :class:`NegativeHit`（疑似命中），
     与规则命中取并集回写 ``negative_hits``（②段 = 规则 ∪ LLM，README 架构）；
  2. A9 重试从 generate 节点内部抽到**图级条件边**：generate 只做单次生成，
     validate 做单次解析＋四类校验，``route_after_validate`` 按「是否通过／
     是否耗尽」路由回 generate（带 feedback）或进 render——校验/降级纯函数仍复用
     gen.validator（validate_all / apply_degradation / RetryOutcome），只把循环
     提到图级，便于 LangGraph 追踪每次尝试；
- entail 调真实 LLM 失败 → ②段退化为仅规则命中 + 渲染层显式标注（决策4），不阻断管线。

Mock 夹具全部〔2099〕人造文号＋自造条款原文（红线⑤⑥）。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from eval.gating import gated
from gen.citation import build_citation_index, build_meta_table, build_report, render_report
from gen.schema import (
    ENTAILMENT_YES,
    HIT_SUSPECT,
    CheckupReport,
    GeneratedSections,
    NegativeHit,
    QueryExtraction,
    SchemaError,
    parse_entailments,
    parse_extraction,
    parse_generated,
    sanitize_entailment_text,
)
from gen.validator import (
    MAX_RETRIES,
    SECTION_FIRST,
    SECTION_MISSING,
    RetryOutcome,
    ValidationIssue,
    ValidationReport,
    _failed_sections_of,
    apply_degradation,
    check_disclaimer,
    validate_all,
)

logger = logging.getLogger(__name__)

# entail 复核失败时在②段渲染的显式标注（决策4：宁可少报不可错报，不阻断管线）
ENTAIL_FAILURE_NOTE = "②段：LLM 蕴含复核未完成，仅显示规则引擎命中结果。"


def _validator_bypass(
    sections: Any, allowed: Any, chunk_texts: Any,
) -> ValidationReport:
    """citation_validator 开关关闭时的替代实现：视作"通过"，不做四类校验。

    结构解析（``parse_generated``）与渲染层免责声明兜底**不受此开关影响**——
    它们是解析防线与产品级红线，不属于"引用确定性校验器"这个可消融模块。
    姿态禁语漏进正文时，评测侧 ``metrics`` 的事后扫描会如实记录（这正是消融
    要展示的"校验器价值"）。
    """
    return ValidationReport(passed=True, issues=())


#: 四类校验的消融接线（任务B）：开关经显式 source 或 contextvar 均可生效；
#: 未进任何消融上下文时按全开处理，生产路径行为不变。
validate_all_gated = gated(
    "citation_validator",
    fallback=_validator_bypass,
    stage="validate.all",
)(validate_all)


class CheckupState(TypedDict, total=False):
    """图状态：节点间传递的全部产物（内存编译不序列化，允许承载 dataclass）。"""

    description: str
    extraction: QueryExtraction
    extraction_json: str
    hits: tuple[dict, ...]
    meta_table: dict[str, Any]
    # [Cn]→引用元数据索引（render 节点产出；LangGraph 只透传 schema 内的键，
    # 这里不声明 citations 就会在终态里静默消失——PR-B.2 线上实测教训）
    citations: dict[str, Any]
    chunk_texts: dict[str, str]
    negative_hits: tuple
    outcome: RetryOutcome
    report: CheckupReport
    rendered_text: str
    degraded: bool
    attempts: int
    failed_sections: tuple[str, ...]
    # 方向4：图级重试边与 entail 降级
    raw_generated: str
    gen_feedback: str | None
    gen_attempts: int
    issues_accum: tuple
    entail_failed: bool
    extraction_failed: bool


@dataclass(frozen=True)
class OrchestrationComponents:
    """编排的外部依赖回调集（骨架＝Mock 夹具；真实适配器逐一替换）。

    签名约定（与 app.pipeline.MockCheckupPipeline 的同名私有方法一致）：
    - ``extract(description) -> LLM JSON 字符串``
    - ``retrieve(description, extraction) -> 命中 dict 元组（chunk_id/text/metadata）``
    - ``rule_scan(description) -> NegativeHit 元组（②段，确定性模板渲染）``
    - ``entail_review(description, hits, feedback) -> 蕴含复核 LLM JSON 字符串``
    - ``generate(description, extraction_json, context_blocks, feedback) -> 生成 LLM JSON``
    """

    extract: Callable[[str], str]
    retrieve: Callable[[str, Any], tuple[dict, ...]]
    rule_scan: Callable[[str], tuple]
    entail_review: Callable[[str, Any, str | None], str]
    generate: Callable[[str, str, str, str | None], str]
    #: 文号 → {title, url}（registry 原文URL 映射；引用对照卡的可点开链接）。
    #: None＝未装配（Mock/注入场景），渲染层只是不带链接，其余字段照常。
    url_map: Mapping[str, Mapping[str, str]] | None = None


def _merge_negative_hits(
    rule_hits: tuple, llm_hits: tuple[NegativeHit, ...]
) -> tuple[NegativeHit, ...]:
    """②段并集：规则命中优先，LLM「蕴含」命中按 citation 去重补充。"""
    merged: dict[str, NegativeHit] = {h.citation: h for h in rule_hits}
    for hit in llm_hits:
        merged.setdefault(hit.citation, hit)
    return tuple(merged.values())


def _retry_feedback(issues: tuple[ValidationIssue, ...]) -> str:
    """把本轮失败原因格式化为重试反馈（SchemaError 单条 / 校验失败汇总）。"""
    if len(issues) == 1 and issues[0].check == "结构解析":
        return issues[0].format()
    return ValidationReport(passed=False, issues=issues).feedback()


def entail_retry_feedback(exc: Exception) -> str:
    """蕴含复核解析失败后的重试反馈（图节点与提前调用共用同一份文案）。

    两处必须逐字相同：反馈文本是「此前全部输出＋解析结果」的确定性函数，
    提前发出的调用靠它对上图节点本来要走的那一轮，才谈得上原样回放。
    """
    return (
        "上一版蕴含复核输出未通过校验，请按以下反馈修正后重新输出完整 JSON 数组：\n"
        f"- {exc}"
    )


def build_checkup_graph(components: OrchestrationComponents) -> Any:
    """编译体检编排图（返回 CompiledGraph；``invoke({"description": ...})`` 触发）。"""

    def parse_node(state: CheckupState) -> dict:
        """①检索前的结构化抽取。

        SchemaError（真实模型偶发非法 JSON）→ 重试 ≤2（与 entail/generate 同款 A9 语义），
        仍失败则**降级为空抽取**（检索退化为仅用原始描述）并置 ``extraction_failed``，
        不阻断管线。主分支此处无重试：一条非法 JSON 会把整批跑批打挂（实测 GLM-5.3
        在第 4 条案例上触发）。
        """
        description = state["description"]
        for attempt in range(1, MAX_RETRIES + 2):
            try:
                extraction_json = components.extract(description)
                return {
                    "extraction": parse_extraction(extraction_json),
                    "extraction_json": extraction_json,
                }
            except SchemaError as exc:
                logger.warning("结构化抽取解析失败（第 %d 次）：%s", attempt, exc)
            except Exception:  # noqa: BLE001 - 网络/key 异常重试无益，直接降级
                logger.warning("结构化抽取调用失败，降级为空抽取", exc_info=True)
                break
        logger.warning("结构化抽取重试耗尽，①段检索降级为仅用原始描述")
        # 降级抽取必须是**合法结构**（过 QueryExtraction.validate：subject_type 合法＋
        # 至少一个条目），否则 parse_extraction 抛 SchemaError 反而打挂管线——与本节点
        # 「不阻断管线」的目标相反（#76 终审抓到的阻断项）。
        empty_json = json.dumps(
            {"subject_type": "其他",
             "construction_items": ["（结构化抽取失败，降级为原始描述检索）"],
             "use_items": [], "terms": []},
            ensure_ascii=False,
        )
        return {
            "extraction": parse_extraction(empty_json),
            "extraction_json": empty_json,
            "extraction_failed": True,
        }

    def retrieve_node(state: CheckupState) -> dict:
        hits = components.retrieve(state["description"], state["extraction"])
        table = build_meta_table(hits)
        return {
            "hits": hits,
            "meta_table": table,
            "chunk_texts": {h["chunk_id"]: h["text"] for h in hits},
        }

    def rule_scan_node(state: CheckupState) -> dict:
        return {"negative_hits": components.rule_scan(state["description"])}

    def entail_node(state: CheckupState) -> dict:
        """真实 LLM 蕴含复核：解析「蕴含」项并并进②段（规则 ∪ LLM）。

        解析失败（SchemaError，如姿态禁语/引用越界/结构错）→ 带反馈重试 ≤2（A9 同款语义），
        仍失败或非 SchemaError（网络/key 异常）→ 降级为仅规则命中，不阻断管线。
        """
        allowed = set(state["meta_table"].keys())
        feedback: str | None = None
        verdicts: tuple | None = None
        for _attempt in range(MAX_RETRIES + 1):
            try:
                raw = components.entail_review(state["description"], state["hits"], feedback)
                raw = sanitize_entailment_text(raw)  # 姿态禁语 → 中性口径（不依赖模型遵循度）
                verdicts = parse_entailments(raw, allowed=allowed)
                break
            except SchemaError as exc:
                feedback = entail_retry_feedback(exc)
            except Exception:  # noqa: BLE001 - 网络/key 异常不重试，退化为仅规则命中
                logger.warning("LLM 蕴含复核失败，②段退化为仅规则命中", exc_info=True)
                return {"entail_failed": True}
        if verdicts is None:
            logger.warning("LLM 蕴含复核重试耗尽，②段退化为仅规则命中")
            return {"entail_failed": True}
        llm_hits = tuple(
            NegativeHit(citation=v.citation, hit_type=HIT_SUSPECT, matched_words=())
            for v in verdicts if v.verdict == ENTAILMENT_YES
        )
        return {"negative_hits": _merge_negative_hits(state["negative_hits"], llm_hits)}

    def generate_node(state: CheckupState) -> dict:
        """单次生成（重试由图级条件边驱动，feedback 从状态携带）。"""
        raw = components.generate(
            state["description"], state["extraction_json"], "", state.get("gen_feedback")
        )
        return {"raw_generated": raw}

    def validate_node(state: CheckupState) -> dict:
        """单次解析＋四类校验；通过/耗尽给 outcome，否则给 feedback 触发重试。"""
        raw = state["raw_generated"]
        attempts = state.get("gen_attempts", 0) + 1
        allowed = set(state["meta_table"].keys())
        chunk_texts = state["chunk_texts"]
        issues_accum = list(state.get("issues_accum", ()))
        try:
            sections = parse_generated(raw, allowed)
        except SchemaError as exc:
            issue = ValidationIssue("结构解析", "整体", f"输出不符合 JSON 结构约定：{exc}")
            issues_accum.append(issue)
            round_issues = (issue,)
            sections = None
        else:
            report = validate_all_gated(sections, allowed, chunk_texts)
            issues_accum.extend(report.issues)
            if report.passed:
                return {
                    "outcome": RetryOutcome(delivered=sections, degraded=False,
                                            attempts=attempts, issues=tuple(issues_accum)),
                    "gen_attempts": attempts,
                }
            round_issues = report.issues

        # 校验失败：未耗尽 → 带反馈重试；耗尽 → 显式降级
        if attempts <= MAX_RETRIES:
            return {
                "gen_feedback": _retry_feedback(round_issues),
                "gen_attempts": attempts,
                "issues_accum": tuple(issues_accum),
            }
        failed = _failed_sections_of(round_issues)
        if sections is None:
            delivered = GeneratedSections(
                policy_items=(), missing_items=(), suggestions=(),
                uncovered_sections=(SECTION_FIRST, SECTION_MISSING),
            )
        else:
            delivered = apply_degradation(sections, failed)
        return {
            "outcome": RetryOutcome(delivered=delivered, degraded=True,
                                    attempts=attempts, issues=tuple(issues_accum),
                                    failed_sections=failed),
            "gen_attempts": attempts,
            "issues_accum": tuple(issues_accum),
        }

    def route_after_validate(state: CheckupState) -> str:
        """条件边路由：有 outcome（通过/耗尽）进 render，否则回 generate 重试。"""
        return "render" if "outcome" in state else "generate"

    def render_node(state: CheckupState) -> dict:
        outcome = state["outcome"]
        report = build_report(
            state["description"],
            outcome.delivered,
            negative_hits=state["negative_hits"],
            table=state["meta_table"],
        )
        degraded_sections = outcome.failed_sections if outcome.degraded else ()
        text = render_report(report, state["meta_table"], degraded_sections=degraded_sections)
        if state.get("entail_failed"):
            text = _insert_entail_note(text)
        if check_disclaimer(text):  # 免责声明最后防线复核（渲染层保证，此处兜底）
            logger.error("渲染成品缺少免责声明（不应发生）")
        return {
            "report": report,
            "rendered_text": text,
            "degraded": outcome.degraded,
            "attempts": outcome.attempts,
            "failed_sections": outcome.failed_sections,
            # 引用对照卡数据源：[Cn]→文号/条款/日期/效力/层级/原文URL。
            # 纯读 meta_table（渲染文本不变），前端卡片与「查看纯文本」共用同一事实。
            "citations": build_citation_index(
                state["meta_table"], getattr(components, "url_map", None)),
        }

    builder = StateGraph(CheckupState)
    builder.add_node("parse", parse_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("rule_scan", rule_scan_node)
    builder.add_node("entail", entail_node)
    builder.add_node("generate", generate_node)
    builder.add_node("validate", validate_node)
    builder.add_node("render", render_node)

    builder.add_edge(START, "parse")
    builder.add_edge("parse", "retrieve")     # 并行分支一：检索
    builder.add_edge("parse", "rule_scan")    # 并行分支二：规则（README 架构：两路并行）
    builder.add_edge("retrieve", "entail")    # 汇合后负面复核
    builder.add_edge("rule_scan", "entail")
    builder.add_edge("entail", "generate")
    builder.add_edge("generate", "validate")
    builder.add_conditional_edges(
        "validate", route_after_validate,
        {"generate": "generate", "render": "render"},
    )
    builder.add_edge("render", END)
    return builder.compile()


def _insert_entail_note(text: str) -> str:
    """把 entail 失败标注插到免责声明之前（免责声明保持末行，姿态红线）。"""
    marker = "免责声明："
    if marker in text:
        index = text.rindex(marker)
        return text[:index] + ENTAIL_FAILURE_NOTE + "\n\n" + text[index:]
    return text + "\n\n" + ENTAIL_FAILURE_NOTE
