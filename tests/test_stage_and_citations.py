"""tests/test_stage_and_citations.py — 阶段进度与引用对照卡（PR-B）契约。

- 阶段通知：components() 五回调先报阶段再执行原实现（语义逐字节不变）；
  run(progress_cb) 线程本地生效、结束后清场；
- 引用对照卡：build_citation_index 纯读 meta_table 组装 [Cn]→元数据，
  url_map 命中补 url，缺失容忍；
- 任务表：submit(prepare=...) 先定 task_id 再造执行函数；update_stage 可见。
"""

from __future__ import annotations

import threading
import types
from pathlib import Path

from app.real_components import (
    RealComponents,
    _notify_stage,
    set_stage_listener,
)
from app.tasks import TaskStore

from gen.citation import ChunkMeta, build_citation_index
from rag.retriever import Hit, RetrievalResult
from rules.engine import NegRuleMatcher
from rules.loader import records_from_dicts
from rules.schema import RuleStore

# ==================== 阶段通知 ====================

def test_notify_stage_calls_listener_and_survives_errors() -> None:
    """监听器在位时收到阶段；监听器抛异常不影响调用方（降级 debug）。"""
    seen: list[str] = []
    set_stage_listener(seen.append)
    try:
        _notify_stage("检索")
        _notify_stage("检索与规则比对")
        assert seen == ["检索", "检索与规则比对"]

        def _boom(_stage: str) -> None:
            raise RuntimeError("listener 崩了")

        set_stage_listener(_boom)
        _notify_stage("解析")  # 不抛
    finally:
        set_stage_listener(None)
    _notify_stage("生成与校验")  # 清场后静默
    assert seen == ["检索", "检索与规则比对"]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"


def _rule_dict() -> dict:
    """合成规则记录（人造文号＋自造条款原文；字段名与 rules/loader 契约一致）。"""
    return {
        "条款原文逐字": "项目资金不得用于购置公务用车。",
        "出处文号+条款号": "粤测农〔2099〕1号 四",
        "条款号": "四",
        "承接列举": False,
        "层级": "省",
        "所在文件效力状态": "有效",
        "等价组建议": {"组号": "G04", "组名": "测试组", "组类型": "锚词组"},
        "负面清单载体文件": True,
        "溯源_文件序号": 1,
        "溯源_文号": "粤测农〔2099〕1号",
        "溯源_标题": "测试用办法（人造数据）",
        "溯源_发布机关": "测试机关",
        "溯源_发布日期": "2099-01-01",
        "溯源_类别": "资金管理办法",
        "组裁定": "接受",
    }


class _FakeRetriever:
    """混合检索器替身：retrieve 原样回给定的命中（命中计划路径的最小闭环）。"""

    def __init__(self, hits: tuple[Hit, ...] = ()) -> None:
        self._hits = hits
        self.backend = types.SimpleNamespace(count=lambda: len(hits))

    def retrieve(self, description: str) -> RetrievalResult:
        return RetrievalResult(query=description, hits=list(self._hits),
                               where={}, candidates=len(self._hits))


def _components_with_fakes() -> RealComponents:
    """注入假检索器＋合成规则库＋MockLLM（与 test_carrier_markers 同款配方）。"""
    store = RuleStore(records_from_dicts([_rule_dict()]))
    return RealComponents(
        CONFIG_PATH, retriever=_FakeRetriever(), matcher=NegRuleMatcher(store))


def test_components_wrappers_report_stages() -> None:
    """五回调包装：先通知阶段再执行原实现（原实现返回值原样透传）。"""
    rc = _components_with_fakes()
    seen: list[str] = []
    set_stage_listener(seen.append)
    try:
        c = rc.components()
        # 规则扫描（合成规则库：零命中，确定性渲染）
        hits = c.rule_scan("某村道路硬化项目")
        assert hits == () and seen[-1] == "检索与规则比对"
        # 解析（MockLLM）
        c.extract("某村道路硬化项目")
        assert seen[-1] == "解析"
    finally:
        set_stage_listener(None)
    # 未传 listener 的线程里不通知、不报错
    c2 = rc.components()
    assert c2.rule_scan("另一段描述") == ()


def test_components_expose_url_map() -> None:
    """url_map 随 components() 暴露（本地有 registry 时非空；空映射传 None）。"""
    rc = _components_with_fakes()
    assert isinstance(rc.url_map, dict)
    exposed = rc.components().url_map
    assert exposed is None or exposed is rc.url_map


# ==================== 引用对照卡 ====================

def _meta(marker: str, doc_no: str) -> ChunkMeta:
    return ChunkMeta(
        citation_id=marker, doc_no=doc_no, clause_no="第九条",
        effective_date="2021-03-22", validity="有效", level="县",
        title="", is_current=True, date_kind="发布日期")


def test_citation_index_maps_meta_and_url() -> None:
    """[Cn]→元数据全字段；url_map 命中补 url 并回填空标题。"""
    table = {"[C1]": _meta("[C1]", "德庆府〔2021〕3号"), "[C2]": _meta("[C2]", "无文号占位")}
    url_map = {
        "德庆府〔2021〕3号": {"title": "", "url": "https://example.gov.cn/a.html"},
    }
    index = build_citation_index(table, url_map)
    assert index["[C1]"]["doc_no"] == "德庆府〔2021〕3号"
    assert index["[C1]"]["url"].endswith("a.html")
    assert index["[C1]"]["date_kind"] == "发布日期"
    assert "url" not in index["[C2]"]  # 未命中 url_map 的标记不带链接


def test_citation_index_without_url_map() -> None:
    """无 url_map（Mock/注入场景）→ 只有元数据字段，不硬造链接。"""
    index = build_citation_index({"[C9]": _meta("[C9]", "某文号")})
    assert set(index["[C9]"]) == {
        "doc_no", "clause_no", "title", "date", "date_kind", "validity", "level"}


# ==================== 任务表 stage ====================

def test_task_store_prepare_and_stage() -> None:
    """submit(prepare=...) 先定号再闭包；update_stage 仅 running 态写入。"""
    store = TaskStore()
    seen_ids: list[str] = []

    def _prepare(task_id: str):
        seen_ids.append(task_id)
        return lambda: {"ok": True}

    task_id = store.submit(lambda: {"legacy": True}, prepare=_prepare)
    assert seen_ids == [task_id]
    for _ in range(100):
        rec = store.get(task_id)
        if rec and rec["status"] == "done":
            break
        threading.Event().wait(0.05)
    assert store.get(task_id)["result"] == {"ok": True}
    assert store.get(task_id)["stage"] is None  # 未上报过阶段

    # running 态才写 stage：造一个慢任务，运行中上报、终态后回调迟到不覆盖
    release = threading.Event()

    def _slow():
        release.wait(5)
        return {"ok": True}

    task2 = store.submit(_slow)
    for _ in range(100):
        rec = store.get(task2)
        if rec and rec["status"] == "running":
            break
        threading.Event().wait(0.02)
    store.update_stage(task2, "检索")
    assert store.get(task2)["stage"] == "检索"
    release.set()
    for _ in range(100):
        rec = store.get(task2)
        if rec and rec["status"] == "done":
            break
        threading.Event().wait(0.05)
    assert store.get(task2)["result"] == {"ok": True}
    store.update_stage(task2, "迟到回调")  # 终态后 no-op
    assert store.get(task2)["stage"] == "检索"

    task3 = store.submit(lambda: {"ok": True})  # 旧签名不受影响
    for _ in range(100):
        rec = store.get(task3)
        if rec and rec["status"] == "done":
            break
        threading.Event().wait(0.05)
    assert store.get(task3)["result"] == {"ok": True}


# ==================== 命中计划缓存 LRU ====================

def test_plan_cache_bounded_and_hit_moves_to_end() -> None:
    """计划缓存有上限（跳过 reset 的路径也不会无限膨胀）；命中把键挪到队尾。"""
    from app.real_components import _PLAN_CACHE_MAX

    rc = _components_with_fakes()
    for i in range(_PLAN_CACHE_MAX + 3):
        rc._plan(f"描述-{i}")  # noqa: SLF001 - 走真实插入路径验证收缩
    keys = list(rc._plans)  # 键带消融签名后缀（描述‖签名）
    assert len(keys) == _PLAN_CACHE_MAX
    assert not keys[0].startswith("描述-0")            # 最旧的被淘汰
    assert keys[-1].startswith(f"描述-{_PLAN_CACHE_MAX + 2}")  # 最新保留
    rc._plan("描述-1")
    assert list(rc._plans)[-1].startswith("描述-1")    # 命中挪到队尾
