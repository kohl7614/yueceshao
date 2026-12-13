"""tests/test_entail_prime.py — 蕴含复核提前发出与等价回放（提速 B1）。

原管线蕴含复核排在检索之后串行执行（单次约半分钟，带反馈重试更久），但它只吃
「描述＋G01-G11 载体清单」，不依赖检索结果。修法：检索开跑前按「稠密恰好取满、
且没有规则条款被稠密块覆盖」的预判标记提前发出**同一次调用**并逐轮记录输出；
图节点跑到蕴含复核时标记逐项一致就直接回放，否则照旧现调——提示词、解析口径
与重试序列都不因此改变。

红线：合成夹具用〔2099〕人造文号与自造条款原文，不含真实政策语料。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from app.real_components import (
    ORIGIN_NEGATIVE,
    RealComponents,
    _EntailReplay,
)

from eval.config import AblationSwitches
from rag.retriever import Hit, RetrievalResult
from rules.engine import NegRuleMatcher
from rules.loader import records_from_dicts
from rules.schema import RuleStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"

CLAUSE = "项目资金不得用于购置公务用车。"
DESC = "我村申报产业项目，拟购置公务用车一辆"


def _rule() -> dict:
    """合成规则记录（人造文号，G04 组，含禁止措辞 → 同时满足载体判据）。"""
    return {
        "条款原文逐字": CLAUSE,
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


class CountingLLM:
    """记录 entail_review 调用（描述、块数、反馈），其余委托 Mock 夹具。"""

    def __init__(self, *, delay: float = 0.0) -> None:
        self.calls: list[tuple[str, int, str | None]] = []
        self._delay = delay

    def extract(self, description: str) -> str:
        from app.pipeline import MOCK_EXTRACTION_JSON

        return MOCK_EXTRACTION_JSON

    def entail_review(self, description: str, hits, feedback: str | None = None) -> str:
        from app.pipeline import MOCK_ENTAILMENT_JSON

        self.calls.append((description, len(hits), feedback))
        if self._delay:
            time.sleep(self._delay)
        return MOCK_ENTAILMENT_JSON

    def generate(self, description, extraction_json, context_blocks, feedback) -> str:
        from app.pipeline import MOCK_GENERATION_JSON

        return MOCK_GENERATION_JSON


class FakeRetriever:
    """假检索器：返回固定命中；可注入延迟模拟真实检索耗时。"""

    def __init__(self, hits: tuple[Hit, ...] = (), delay: float = 0.0) -> None:
        self._hits = hits
        self._delay = delay
        self.queries: list[str] = []

    def retrieve(self, query: str, **_kwargs) -> RetrievalResult:
        self.queries.append(query)
        if self._delay:
            time.sleep(self._delay)
        return RetrievalResult(query=query, hits=list(self._hits), where={"is_current": True})


def _components(*, hits: tuple[Hit, ...] = (), llm: CountingLLM | None = None,
                delay: float = 0.0) -> tuple[RealComponents, CountingLLM]:
    store = RuleStore(records_from_dicts([_rule()]))
    components = RealComponents(
        CONFIG_PATH, retriever=FakeRetriever(hits, delay=delay),
        matcher=NegRuleMatcher(store))
    counting = llm or CountingLLM()
    components._llm = counting  # noqa: SLF001 - 测试注入点
    return components, counting


def _wait_replays(components: RealComponents, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with components._entail_lock:  # noqa: SLF001
            if all(r.done.is_set() for r in components._entail_replays.values()):  # noqa: SLF001
                return
        time.sleep(0.02)
    raise AssertionError("提前调用未在时限内结束")


class TestPrimeFiresBeforeRetrieval:
    def test_entail_call_recorded_while_retrieval_in_flight(self) -> None:
        """prime 立即返回、提前调用与检索并行；回放命中后图回调零现调。"""
        components, llm = _components(delay=0.4)  # 检索慢于提前调用

        started = time.monotonic()
        components.prime(DESC)
        prime_elapsed = time.monotonic() - started
        assert prime_elapsed < 0.2, "prime 必须立即返回（不能等检索）"

        time.sleep(0.05)
        assert llm.calls and llm.calls[0][0] == DESC, "提前调用应已发出（不等检索）"
        assert llm.calls[0][2] is None, "提前调用首轮不带反馈"

        raw = components._entail(DESC, ())  # noqa: SLF001 - 验证回放路径
        _wait_replays(components)
        assert raw  # MOCK_ENTAILMENT_JSON 回放值
        assert len(llm.calls) == 1, "回放命中后不得出现第二次（现调）"

    def test_empty_description_is_noop(self) -> None:
        components, llm = _components()
        components.prime("   ")
        _wait_replays(components)
        assert not llm.calls

    def test_ablated_entail_does_not_prime(self) -> None:
        """开关关闭时图节点拿到的是空复核结果，提前调用纯属浪费。"""
        components, llm = _components()
        components.set_ablation(AblationSwitches.default().with_overrides(entail_review=False))
        components.prime(DESC)
        _wait_replays(components)
        assert not llm.calls

    def test_second_prime_same_description_does_not_duplicate(self) -> None:
        components, llm = _components()
        components.prime(DESC)
        components.prime(DESC)
        _wait_replays(components)
        assert len(llm.calls) == 1


class TestReplayEquivalence:
    def test_feedback_round_replayed_after_retrieval(self) -> None:
        """提前线程按图节点同样的口径跑首轮＋反馈重试；节点各轮都能回放对应输出。"""
        components, _llm = _components()

        class FlakyFirst:
            """首轮输出含**不可挽救**的 verdict（枚举外且无别名，PR-C 挽救后仍拒收）
            → 提前线程触发带反馈第二轮；第二轮记录一份合法输出后停止（模拟
            「重试成功」，与图节点将要走的序列同形）。注意：不能用 reason 空串
            作失败模式——PR-C 的逐条挽救会把空 reason 救回、不再触发重试。"""
            def extract(self, description: str) -> str:
                from app.pipeline import MOCK_EXTRACTION_JSON
                return MOCK_EXTRACTION_JSON

            def entail_review(self, description, hits, feedback=None):
                if feedback is None:
                    return '[{"citation": "[C1]", "verdict": "天知道", "reason": "……"}]'
                return '[{"citation": "[C1]", "verdict": "不蕴含", "reason": "描述未涉及禁止用途"}]'

            def generate(self, *args):  # pragma: no cover
                raise AssertionError("本用例不走生成")

        components._llm = FlakyFirst()  # noqa: SLF001
        components.prime(DESC)
        _wait_replays(components)

        with components._entail_lock:  # noqa: SLF001
            replay = components._entail_replays.pop(next(iter(components._entail_replays)))  # noqa: SLF001
        assert None in replay.attempts and any(k is not None for k in replay.attempts), (
            "提前线程应记录首轮＋反馈轮两次输出")
        feedback_key = next(k for k in replay.attempts if k is not None)
        assert "上一版蕴含复核输出未通过校验" in feedback_key, "反馈文案与图节点同源"

        first = components._entail(DESC, ())  # noqa: SLF001
        assert first == replay.attempts[None]
        second = components._entail(DESC, (), feedback_key)  # noqa: SLF001
        assert second == replay.attempts[feedback_key]

    def test_carriers_identical_to_final_plan(self) -> None:
        """预判载体清单与最终计划逐项一致（origin/标记/原文）。"""
        components, _llm = _components()
        provisional = components._provisional_plan(DESC)  # noqa: SLF001
        final = components._plan(DESC)  # noqa: SLF001
        assert components._entail_signature(provisional) == components._entail_signature(final)  # noqa: SLF001
        assert [h["chunk_id"] for h in provisional.carrier_hits] == [
            h["chunk_id"] for h in final.carrier_hits]
        assert all(h["metadata"]["origin"] == ORIGIN_NEGATIVE
                   for h in provisional.carrier_hits)


class TestMismatchFallsBackToFreshCall:
    def test_changed_plan_recomputes_fresh(self) -> None:
        """检索后计划与预判不一致（规则命中插入新标记）→ 作废预判、现调。"""
        components, llm = _components()
        components.prime(DESC)
        _wait_replays(components)
        # 检索完成后命中计划多出规则块 → 载体/标记签名变化
        with components._entail_lock:  # noqa: SLF001
            replay = next(iter(components._entail_replays.values()))  # noqa: SLF001
        with components._entail_lock:  # noqa: SLF001
            replay.signature = ((), frozenset())
        components._entail(DESC, ())  # noqa: SLF001
        assert len(llm.calls) == 2, "签名不一致必须现调（第二次调用）"
        assert llm.calls[1][2] is None, "现调首轮不带反馈"

    def test_replay_wait_timeout_falls_back(self) -> None:
        """提前调用迟迟不出结果 → 节点不再等、改现调（防网络挂死拖住请求）。"""
        components, llm = _components()
        with components._entail_lock:  # noqa: SLF001
            stuck = _EntailReplay(signature=((), frozenset()), carriers=())
            components._entail_replays["k‖default"] = stuck  # noqa: SLF001
        plan = components._plan(DESC)  # noqa: SLF001
        signature = components._entail_signature(plan)  # noqa: SLF001
        assert signature != ((), frozenset())
        components._entail(DESC, ())  # noqa: SLF001
        assert len(llm.calls) == 1


class TestLifecycle:
    def test_reset_plans_clears_replays(self) -> None:
        components, _llm = _components()
        components.prime(DESC)
        _wait_replays(components)
        assert components._entail_replays
        components.reset_plans()
        assert not components._entail_replays

    def test_prime_thread_is_daemon_and_solo(self) -> None:
        """提前调用在独立线程（不占检索线程）；线程名可辨识。"""
        names: list[str] = []
        original = threading.Thread

        def spy(*args, **kwargs):
            thread = original(*args, **kwargs)
            names.append(thread.name)
            return thread

        components, _llm = _components()
        threading.Thread = spy  # type: ignore[assignment]
        try:
            components.prime(DESC)
        finally:
            threading.Thread = original
        _wait_replays(components)
        assert "entail-replay" in names
