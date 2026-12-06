"""tests/test_warmup.py — 启动预热（prewarm）契约。

预热只改变模型权重「何时」加载，不改变任何检索/生成行为：warm_up 走产线同一
命中计划路径（零 LLM 调用），状态机 not_started → warming → ready | failed
原地更新；/health 仅在预热启动后如实追加 warmup 字段（未启动不硬造）；
嵌入/重排懒加载加双重检查锁——预热线程与请求线程并发首用只读一次权重。
"""

from __future__ import annotations

import sys
import threading
import time
import types

from app.real_components import RealCheckupPipeline
from app.real_main import _spawn_warmup, create_real_app
from fastapi import FastAPI

# ==================== 预热状态机 ====================

class _FakeComponents:
    """最小组件替身：health_info 所需装配事实＋可注入异常的 _plan。"""

    def __init__(self, *, plan_error: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.plan_error = plan_error
        self._retriever = types.SimpleNamespace(  # noqa: SLF001 - 模拟真实属性名
            backend=types.SimpleNamespace(count=lambda: 5))
        self._config = {"retrieval": {}}  # noqa: SLF001
        self.llm_backend = "MockLLM"

    def reset_plans(self) -> None:
        self.calls.append("reset_plans")

    def _plan(self, description: str):  # noqa: SLF001 - 与真实组件同名同位
        self.calls.append(f"plan:{description}")
        if self.plan_error is not None:
            raise self.plan_error
        return types.SimpleNamespace(dense_hits=(1, 2), rule_hits=(3,))


def _pipeline(**kw) -> RealCheckupPipeline:
    return RealCheckupPipeline(components=_FakeComponents(**kw))  # type: ignore[arg-type]


def test_warmup_not_started_by_default() -> None:
    """未预热时状态如实为 not_started，/health 不硬造 warmup 字段。"""
    pipe = _pipeline()
    assert pipe.warmup["status"] == "not_started"
    assert "warmup_status" not in pipe.health_info()


def test_warmup_success_updates_state_and_runs_plan() -> None:
    """预热走产线路径：先清缓存再算计划；状态 ready＋耗时落盘。"""
    pipe = _pipeline()
    state = pipe.warm_up()
    assert state["status"] == "ready"
    assert state["error"] is None
    assert isinstance(state["elapsed_ms"], int)
    calls = pipe.components.calls  # type: ignore[attr-defined]
    assert calls[0] == "reset_plans"
    assert calls[1].startswith("plan:")
    assert pipe.warmup["status"] == "ready"


def test_warmup_failure_is_nonfatal() -> None:
    """计划失败 → failed＋错误信息截断存档；异常不外抛（服务继续可用）。"""
    pipe = _pipeline(plan_error=RuntimeError("索引目录不可读" * 30))
    state = pipe.warm_up()
    assert state["status"] == "failed"
    assert "索引目录不可读" in state["error"]
    assert len(state["error"]) <= 200
    assert isinstance(state["elapsed_ms"], int)


def test_warmup_custom_description() -> None:
    """可指定预热描述（默认常量之外；回归脚本用）。"""
    pipe = _pipeline()
    pipe.warm_up("村级道路硬化")
    calls = pipe.components.calls  # type: ignore[attr-defined]
    assert calls[1] == "plan:村级道路硬化"


def test_health_info_reports_warmup_after_start() -> None:
    """预热启动后 /health 事实追加 warmup 字段（诚实增减，不破坏旧键集）。"""
    pipe = _pipeline()
    pipe.warm_up()
    info = pipe.health_info()
    assert info["warmup_status"] == "ready"
    assert isinstance(info["warmup_elapsed_ms"], int)


# ==================== 入口 spawn 开关 ====================

def test_create_real_app_spawn_control(monkeypatch) -> None:
    """warmup=True 起预热线程、False 不起；注入 fake pipeline 不触发真实装配。"""
    spawned: list[str] = []

    class _FakePipe:
        name = "fake"

        def health_info(self) -> dict:
            return {}

        def warm_up(self) -> dict:
            spawned.append("warm")
            return {"status": "ready"}

    monkeypatch.setattr(
        "app.real_main.build_real_pipeline", lambda *a, **k: _FakePipe())
    monkeypatch.setattr("app.real_main.create_app", lambda *, pipeline: FastAPI())

    assert create_real_app(llm=object(), warmup=False) is not None
    time.sleep(0.3)
    assert spawned == []  # warmup=False：不预热

    assert create_real_app(llm=object(), warmup=True) is not None
    time.sleep(0.3)
    assert spawned == ["warm"]  # warmup=True：预热线程跑过一次


def test_spawn_warmup_is_daemon_thread(monkeypatch) -> None:
    """预热线程为 daemon：不阻塞进程退出（systemd 停服务不需要等预热）。"""
    started = threading.Event()

    class _SlowPipe:
        name = "slow"

        def health_info(self) -> dict:
            return {}

        def warm_up(self) -> dict:
            started.set()
            threading.Event().wait(30)
            return {}

    monkeypatch.setattr("app.real_main.build_real_pipeline", lambda *a, **k: _SlowPipe())
    thread = _spawn_warmup(_SlowPipe())
    assert started.wait(2)
    assert thread.daemon is True


# ==================== 懒加载双重检查锁 ====================

def test_embedder_concurrent_first_use_loads_once(monkeypatch) -> None:
    """嵌入模型并发首用只构造一次（预热线程 vs 请求线程的竞态回归）。"""
    constructions: list[int] = []
    lock = threading.Lock()
    gate = threading.Event()

    fake_st = types.ModuleType("sentence_transformers")

    class _FakeST:
        def __init__(self, *a, **k) -> None:
            with lock:
                constructions.append(1)
            gate.wait(2)  # 拉长加载窗口，放大竞态

    fake_st.SentenceTransformer = _FakeST
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    from rag.indexer import EmbedderConfig, Qwen3Embedder

    embedder = Qwen3Embedder(EmbedderConfig(device="cpu"))
    barrier = threading.Barrier(2)
    loaded: list[object] = []

    def _touch() -> None:
        barrier.wait()
        loaded.append(embedder.model)

    threads = [threading.Thread(target=_touch) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    gate.set()
    assert len(loaded) == 2
    assert loaded[0] is loaded[1]
    assert len(constructions) == 1


def test_reranker_concurrent_first_use_loads_once(monkeypatch) -> None:
    """重排模型并发首用只构造一次（同一竞态的另一侧）。"""
    constructions: list[int] = []
    lock = threading.Lock()
    gate = threading.Event()

    fake_st = types.ModuleType("sentence_transformers")

    class _FakeCE:
        def __init__(self, *a, **k) -> None:
            with lock:
                constructions.append(1)
            gate.wait(2)

    fake_st.CrossEncoder = _FakeCE
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    from rag.rerank import CrossEncoderScorer, RerankerConfig

    scorer = CrossEncoderScorer(RerankerConfig())
    monkeypatch.setattr(scorer, "_resolve_source", lambda: "fake/model")
    barrier = threading.Barrier(2)
    loaded: list[object] = []

    def _touch() -> None:
        barrier.wait()
        loaded.append(scorer._load())  # noqa: SLF001 - 测试竞态需直达加载点

    threads = [threading.Thread(target=_touch) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    gate.set()
    assert len(loaded) == 2
    assert loaded[0] is loaded[1]
    assert len(constructions) == 1
