"""tests/test_plan_query_clean.py — 命中计划缓存键不得污染检索查询（线上缺陷回归）。

缺陷（2026-12-12 服务器日志查实，自 PR#125 引入缓存起）：``_plan`` 把缓存键
（描述 + ``‖`` + 消融签名）当正文传给 ``_compute_plan``，于是向量化、BM25 与重排
拿到的查询都带着 ``‖default`` 尾巴。重排最高分因此被拉低（实测 10 条查询里 7 条
前 8 名集合变化），而 τ 质量门口径是按干净查询标定的。

缓存键只用来做键：送进检索与规则匹配的必须是原始描述本身。

红线：合成夹具用〔2099〕人造文号与自造条款原文，不含真实政策语料。
"""

from __future__ import annotations

from pathlib import Path

from app.real_components import RealComponents

from eval.config import AblationSwitches
from rag.retriever import Hit, RetrievalResult
from rules.engine import NegRuleMatcher
from rules.loader import records_from_dicts
from rules.schema import RuleStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"

DESC = "我村申报产业项目，拟购置公务用车一辆"


def _rule() -> dict:
    """合成规则记录（人造文号，G04 组，含禁止措辞）。"""
    return {
        "条款原文逐字": "项目资金不得用于购置公务用车。",
        "出处文号+条款号": "粤测农〔2099〕1号 四",
        "条款号": "四",
        "承接列举": False,
        "层级": "省",
        "所在文件效力状态": "有效",
        "等价组建议": {"组号": "G04", "组名": "测试组", "组类型": "锚词组"},
        "负面清单载体文件": False,
        "溯源_文件序号": 1,
        "溯源_文号": "粤测农〔2099〕1号",
        "溯源_标题": "测试用办法（人造数据）",
        "溯源_发布机关": "测试机关",
        "溯源_发布日期": "2099-01-01",
        "溯源_类别": "资金管理办法",
        "组裁定": "接受",
    }


class RecordingRetriever:
    """记录每次检索收到的查询；返回固定命中。"""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str, **_kwargs) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(query=query, hits=(), where={"is_current": True})


class RecordingMatcher:
    """记录每次规则匹配收到的描述；其余委托给真实匹配器。"""

    def __init__(self, inner: NegRuleMatcher) -> None:
        self._inner = inner
        self.store = inner.store
        self.queries: list[str] = []

    def match(self, description: str):
        self.queries.append(description)
        return self._inner.match(description)


def _hit() -> Hit:
    return Hit(
        chunk_id="1-0004", text="（无关正文）", score=0.9, distance=0.1,
        metadata={"serial": 1, "clause_index": 9, "category": "资金管理办法"},
    )


def _components() -> tuple[RealComponents, RecordingRetriever, RecordingMatcher]:
    retriever = RecordingRetriever()
    matcher = RecordingMatcher(NegRuleMatcher(RuleStore(records_from_dicts([_rule()]))))
    components = RealComponents(CONFIG_PATH, retriever=retriever, matcher=matcher)
    return components, retriever, matcher


class TestQueriesAreTheRawDescription:
    def test_default_state_sends_raw_description(self) -> None:
        components, retriever, matcher = _components()

        components._plan(DESC)  # noqa: SLF001 - 直接验证计划计算路径

        assert retriever.queries == [DESC], "检索查询被缓存键后缀污染"
        assert matcher.queries == [DESC], "规则匹配的描述被缓存键后缀污染"

    def test_ablation_state_sends_raw_description(self) -> None:
        """带消融签名时同样只送原始描述（评测跑批走的就是这条路径）。"""
        components, retriever, matcher = _components()
        components.set_ablation(AblationSwitches.default())

        components._plan(DESC)  # noqa: SLF001

        assert retriever.queries == [DESC]
        assert matcher.queries == [DESC]

    def test_retrieval_query_has_no_signature_separator(self) -> None:
        """即使描述本身含 ``‖``，送进检索的也只能是描述原文，不多一个分隔符。"""
        description = "拟建冷链仓库‖配套购置分拣设备，共投入两百万元"
        components, retriever, _matcher = _components()

        components._plan(description)  # noqa: SLF001

        assert retriever.queries == [description]


class TestCacheStillIsolatesBySignature:
    def test_same_description_different_signature_recomputes(self) -> None:
        """缓存键的隔离语义不变：换一组开关，同一描述必须重新检索。"""
        components, retriever, _matcher = _components()

        components._plan(DESC)  # noqa: SLF001
        components.set_ablation(AblationSwitches.default().with_overrides(rule_scan=False))
        components._plan(DESC)  # noqa: SLF001

        assert retriever.queries == [DESC, DESC]

    def test_cache_hit_does_not_recompute(self) -> None:
        components, retriever, matcher = _components()

        first = components._plan(DESC)  # noqa: SLF001
        second = components._plan(DESC)  # noqa: SLF001

        assert first is second
        assert retriever.queries == [DESC]
        assert matcher.queries == [DESC]


def test_hit_metadata_shape_untouched() -> None:
    """顺手钉住：稠密命中的标记分配与元数据别名不受本次修复影响。"""
    retriever = RecordingRetriever()
    hits = (_hit(),)
    retriever.retrieve = lambda query, **_kw: RetrievalResult(  # type: ignore[method-assign]
        query=query, hits=list(hits), where={"is_current": True})
    matcher = NegRuleMatcher(RuleStore(records_from_dicts([_rule()])))
    components = RealComponents(CONFIG_PATH, retriever=retriever, matcher=matcher)

    plan = components._plan(DESC)  # noqa: SLF001

    dense = [h for h in plan.hits if h["metadata"]["origin"] == "retrieval"]
    assert [h["chunk_id"] for h in dense] == ["[C1]"]
    assert dense[0]["metadata"]["source_chunk_id"] == "1-0004"
    assert plan.retrieval.query == DESC
