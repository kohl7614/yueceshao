"""tests/test_gate_incremental.py — 质量门增量重试只算新增候选（提速 B2）。

旧实现重试轮 ``fetch(80)`` 后把 80 条**全部重排**——前 40 条的分数白算一遍
（2 核服务器约 70–100 秒），且第二次 fetch 是一次完整检索（重新编码查询）。

新实现等价性前提（真索引实测）：
1. 融合候选是「稠密 40＋BM25 40」的固定并集排序，``fetch(n)`` 的 ``n`` 只截断
   输出——``fetch(最大池)[:n]`` 与 ``fetch(n)`` 逐位一致；
2. 增量 logit 与全量重算逐位一致（逐对打分与批次组成无关）。

据此一次取满最大池、首轮只算前 ``top_k_in`` 条、重试轮复用首轮 logit。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from rag.rerank import GateRunner, QualityGate, Reranker, RerankerConfig, sigmoid
from tests.test_rerank import FakeScorer, make_hit


class CountingScorer:
    """按调用轮次给分的假打分器：第 1 次调用（首轮）给 ``first``，之后给 ``second``。

    若实现错误地在重试轮重复打分首轮候选，那些候选会拿到 ``second`` 值，
    最终 logit 立即可见；``scored_texts`` 按出现顺序记录，可断言无重复。
    """

    def __init__(self, first: float = -1.0, second: float = 2.0) -> None:
        self.scored_texts: list[str] = []
        self.call_sizes: list[int] = []
        self._first = first
        self._second = second

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.call_sizes.append(len(passages))
        value = self._first if len(self.call_sizes) == 1 else self._second
        self.scored_texts.extend(passages)
        return [value] * len(passages)


def _pool(total: int) -> list[Any]:
    return [make_hit(f"9-{index:04d}", f"无关内容{index}") for index in range(total)]


class TestIncrementalScoring:
    def test_retry_scores_only_new_candidates(self) -> None:
        """首轮 40 条＋重试轮 40 条＝80 次打分；首轮候选不被重复打分。"""
        pool = _pool(80)
        scorer = CountingScorer(first=-1.0, second=2.0)  # 重试轮新候选拿高分过门
        config = RerankerConfig(top_k_in=40, top_k_out=3, tau=0.5, max_attempts=2)
        runner = GateRunner(Reranker(scorer, config), QualityGate(config), config)

        result = runner.run("查询", lambda size: pool[:size])

        assert scorer.call_sizes == [40, 40], f"两轮各算 40 条，实际 {scorer.call_sizes}"
        assert len(scorer.scored_texts) == len(set(scorer.scored_texts)) == 80, (
            "每个候选只被打分一次（重复打分会体现在 scored_texts 里）")
        assert result.attempts == 2 and result.gate.passed
        # top3 全部来自重试轮的新候选（高分 2.0）；首轮低分候选未被二次覆盖——
        # 若实现错误地在重试轮重算首轮 40 条，它们的 logit 会变成 second 值
        assert [hit.logit for hit in result.hits] == [2.0, 2.0, 2.0]

    def test_first_round_pass_scores_only_first_slice(self) -> None:
        """首轮过门：只打分前 top_k_in 条，不碰池子其余部分。"""
        pool = _pool(80)
        scorer = CountingScorer(first=3.0)  # 首轮就过门
        config = RerankerConfig(top_k_in=40, tau=0.3, max_attempts=2)
        runner = GateRunner(Reranker(scorer, config), QualityGate(config), config)

        result = runner.run("查询", lambda size: pool[:size])

        assert scorer.call_sizes == [40]
        assert result.attempts == 1 and result.gate.passed

    def test_incremental_result_matches_full_rerank(self) -> None:
        """增量路径的最终排序与「80 条一次 rerank」逐字节一致（同组 logit）。"""
        weak = _pool(40)
        strong = [make_hit(f"1-{index:04d}", f"关键内容{index}") for index in range(40)]
        pool = weak + strong

        class KeywordScorer:
            """确定性打分器：含「关键」给 2.5，否则 -3.0。"""
            def score(self, query: str, passages: Sequence[str]) -> list[float]:
                return [2.5 if "关键" in text else -3.0 for text in passages]

        config = RerankerConfig(top_k_in=40, top_k_out=8, tau=0.5, max_attempts=2)
        reranker = Reranker(KeywordScorer(), config)
        incremental = GateRunner(reranker, QualityGate(config), config).run(
            "查询", lambda size: pool[:size])

        # 直接对全池一次 rerank（增量实现同款「打分→带分重排」链路）：
        # KeywordScorer 全量 80 条时弱候选全 -3 → 全量分数与增量分数一致
        full_logits = reranker.score_logits("查询", pool)
        full = reranker.rerank_scored("查询", pool, full_logits, top_k_in=80)
        full.gate = QualityGate(config).evaluate(full)
        assert [(h.chunk_id, h.logit, h.rank) for h in incremental.hits] == [
            (h.chunk_id, h.logit, h.rank) for h in full.hits]
        assert incremental.gate.passed and full.gate.passed

    def test_saturated_pool_scores_nothing_extra(self) -> None:
        """池子小于 top_k_in：第二轮零新增打分，且不重复算已有候选。"""
        pool = _pool(3)
        scorer = CountingScorer(first=-1.0, second=2.0)
        config = RerankerConfig(top_k_in=40, tau=0.5, max_attempts=2)
        runner = GateRunner(Reranker(scorer, config), QualityGate(config), config)

        result = runner.run("查询", lambda size: pool[:size])

        assert scorer.call_sizes == [3]
        assert len(scorer.scored_texts) == 3, "第二轮不得重复打分"
        assert result.attempts == 2 and not result.gate.passed


class TestScoredRerankContract:
    def test_rerank_scored_matches_rerank(self) -> None:
        """rerank_scored 与 rerank 对同一批候选、同一打分器输出逐字节一致。"""
        pool = _pool(20)
        scorer = FakeScorer({"关键": 2.0}, default=-4.0)
        config = RerankerConfig(top_k_in=10, top_k_out=5, tau=0.3)
        reranker = Reranker(scorer, config)

        direct = reranker.rerank("查询", pool)
        logits = reranker.score_logits("查询", pool[:10])
        recomposed = reranker.rerank_scored("查询", pool[:10], logits)

        assert [(h.chunk_id, h.logit, h.rerank_score, h.rank, h.source_rank)
                for h in direct.hits] == [
            (h.chunk_id, h.logit, h.rerank_score, h.rank, h.source_rank)
            for h in recomposed.hits]
        assert direct.query == recomposed.query
        assert direct.candidate_count == recomposed.candidate_count

    def test_score_logits_clamps_non_finite(self) -> None:
        """score_logits 把 NaN/Inf 压到 NON_FINITE_LOGIT（与 rerank 同口径）。"""
        from rag.rerank import NON_FINITE_LOGIT

        class NaNScorer:
            def score(self, query: str, passages: Sequence[str]) -> list[float]:
                return [float("nan"), float("inf"), 1.0][: len(passages)]

        reranker = Reranker(NaNScorer(), RerankerConfig())
        logits = reranker.score_logits("查询", _pool(3))
        assert logits == [NON_FINITE_LOGIT, NON_FINITE_LOGIT, 1.0]

    def test_score_logits_length_mismatch_raises(self) -> None:
        from tests.test_rerank import BrokenScorer

        reranker = Reranker(BrokenScorer(), RerankerConfig())
        try:
            reranker.score_logits("查询", _pool(3))
        except RuntimeError as exc:
            assert "打分器返回" in str(exc)
        else:
            raise AssertionError("长度不符必须抛错")

    def test_rerank_empty_paths_via_scored(self) -> None:
        """空候选/空 query 的空路径语义不变（reason 区分两种空）。"""
        reranker = Reranker(FakeScorer({}), RerankerConfig())
        empty_candidates = reranker.rerank_scored("查询", [], [])
        assert empty_candidates.gate.reason == "empty_candidates"
        empty_query = reranker.rerank_scored("", _pool(3), [])
        assert empty_query.gate.reason == "empty_query"
        assert empty_query.candidate_count == 3

    def test_sigmoid_still_applied_to_reused_logits(self) -> None:
        """复用的 logit 在 rerank_scored 里照常过 sigmoid（分数口径不变）。"""
        pool = _pool(4)
        scorer = FakeScorer({}, default=0.0)  # logit 0 → sigmoid 0.5
        reranker = Reranker(scorer, RerankerConfig(tau=0.3))
        logits = reranker.score_logits("查询", pool)
        result = reranker.rerank_scored("查询", pool, logits)
        assert result.hits[0].rerank_score == pytest.approx(sigmoid(0.0), abs=1e-9)
