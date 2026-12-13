"""app/real_components.py — 真实检索适配器：稠密检索接 Chroma 索引＋规则扫描接数据仓。

背景（feat/real-retrieval，承接 feat/app-skeleton 的编排骨架）
----------------------------------------------------------------
:class:`app.graph.OrchestrationComponents` 有五个回调注入点。骨架阶段（#36/#38）全部
用 Mock 夹具；本模块把其中**两个**换成真实实现，让编排图第一次跑在真数据上：

- ``retrieve``：``rag.retriever.DenseRetriever``（ChromaBackend＋RetrievalConfig）——
  查询经 Qwen3-Embedding-0.6B 编码后做 top-k 稠密检索，``is_current`` 时效硬过滤
  默认前置（A6），红线④在检索端再兜底一次；
- ``rule_scan``：``rules.loader.load_store_from_config``＋``NegRuleMatcher``——
  负面清单规则全量确定性扫描（②段不走检索），命中行转 ``gen.schema.NegativeHit``
  （hit_type="规则命中"，matched_words 按概念组配对）；
- ``extract`` / ``entail_review`` / ``generate``：本步仍用 Mock 夹具
  （``app.pipeline`` 的合法 JSON），文件内预留 :class:`QwenLLM`（OpenAI 兼容客户端，
  key 只从 ``.env``／环境变量 ``DASHSCOPE_API_KEY`` 读取，缺失即抛清晰错误）。

编排图形状的适配
----------------
图里检索命中的形状是 ``{"chunk_id", "text", "metadata"}``（与 Mock 夹具同构），且
``chunk_id`` 同时充当渲染层的引用标记 ``[Cn]``（``gen.citation.build_meta_table`` 用它
当表键，校验器的标记白名单也只认 ``[C数字]`` 形态）。真实索引的 chunk_id 是
``{序号}-{顺序号}``，因此适配器按检索顺序**重新分配标记** ``[C1]..[Ck]``，真实
chunk_id 保留在 ``metadata.source_chunk_id`` 便于溯源。

②段引用为什么也能解析
----------------------
②段（负面清单命中）是规则库全量扫描的结果，不依赖稠密召回——大多数规则条款不会
出现在 top-k 里。但图节点只用**检索命中**建元数据表，NegativeHit 标记若查不到表项，
渲染层只能输出「依据标注缺失」。所以适配器把规则命中对应的条款块也并入命中列表
（``metadata.origin = "rules"``，文号/条款号/层级/效力全部取自数据仓规则库的溯源
字段——真数据、非编造），保证②段引用完整可回溯。规则条款的正文用规则库逐字原文
（与索引块同源），不额外抓取。

红线遵守
--------
- 文号全部来自检索返回的元数据或数据仓规则库溯源字段，适配器不拼接、不猜测；
- 姿态：②段是「命中提示（建议对照原文）」，渲染层不输出结论性措辞；
- 审计公告不进检索（``rag.retriever`` 检索端兜底）；索引与模型权重本机存放、不入 git。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as _dc_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.graph import OrchestrationComponents, build_checkup_graph, entail_retry_feedback
from app.pipeline import (
    MOCK_ENTAILMENT_JSON,
    MOCK_EXTRACTION_JSON,
    MOCK_GENERATION_JSON,
    PipelineResult,
)
from eval.config import AblationSwitches
from eval.gating import SwitchTrace, ablation_context, gated
from gen.prompts import (
    CONTEXT_BLOCK_FORMAT,
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
    GENERATION_SYSTEM_PROMPT,
    GENERATION_TEMPERATURE,
    GENERATION_USER_TEMPLATE,
    NEGATIVE_ENTAILMENT_SYSTEM_PROMPT,
    NEGATIVE_ENTAILMENT_USER_TEMPLATE,
    render_prompt,
)
from gen.schema import (
    HIT_RULE,
    NegativeHit,
    SchemaError,
    parse_entailments,
    sanitize_entailment_text,
)
from gen.validator import MAX_RETRIES
from rag.chunker import zh_number_to_int
from rag.retriever import DenseRetriever, Hit, RetrievalResult
from rules.engine import MatchResult, NegRuleMatcher, RuleHit
from rules.lexicon import FORBIDDEN_USE_CONCEPTS
from rules.loader import load_store_from_config
from rules.schema import RuleRecord, display_priority_key

logger = logging.getLogger(__name__)

# —— 阶段进度：模块级监听器。不用 threading.local——LangGraph 的并行分支
# （retrieve‖rule_scan）在自己的线程里执行节点，thread-local 在那里不可见，
# 实测检索/规则两段丢阶段。单 worker（--workers 1）串行语义下模块级全局
# 安全：同一时刻只有一个体检在跑，run() 结束即清场。
# 监听器异常只降级为 debug，绝不影响体检本身。
_stage_listener = None


def set_stage_listener(listener) -> None:
    global _stage_listener
    _stage_listener = listener


def _notify_stage(stage: str) -> None:
    listener = _stage_listener
    if callable(listener):
        try:
            listener(stage)
        except Exception:  # noqa: BLE001 - 进度上报失败不影响主流程
            logger.debug("stage listener 失败", exc_info=True)


def _stage_wrapped(stage: str, fn):
    def wrapped(*args, **kwargs):
        _notify_stage(stage)
        return fn(*args, **kwargs)
    return wrapped

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"

ORIGIN_RETRIEVAL = "retrieval"
"""命中来自稠密检索（真索引块）。"""

ORIGIN_RULES = "rules"
"""命中来自负面清单规则库（②段条款块，保证引用可解析）。"""

ORIGIN_NEGATIVE = "negative-list"
"""命中来自 G01-G11 禁止用途载体（②段蕴含复核的待审条款，不参与①段生成）。"""

_G01G11_GROUPS = frozenset(f"G{i:02d}" for i in range(1, 12))
_NEGATIVE_WORDS = ("不得", "禁止", "严禁")

_UNCLAUSED_MARK = "未分条"
_CLAUSE_NO_PATTERN = re.compile(r"^第?\s*([0-9一二三四五六七八九十百零〇两]+)\s*条?$")

# query_decomposition 开关关闭时的替代抽取输出：合法（能过 parse_extraction 校验）
# 且不含任何文号/结论性措辞——生成段据此知道"本次没有结构化抽取可用"。
_EMPTY_EXTRACTION_JSON = json.dumps(
    {"subject_type": "其他", "construction_items": ["（查询分解已关闭，无结构化抽取）"],
     "use_items": [], "terms": []},
    ensure_ascii=False)


class RealAdapterError(RuntimeError):
    """真实适配器装配失败（索引／模型／规则库缺失，报错带可操作提示）。"""


class QwenKeyMissingError(RealAdapterError):
    """未配置 DASHSCOPE_API_KEY（.env 或环境变量），LLM 调用被明确拒绝。"""


# ================================================================ 配置与 .env


def _load_config(config_path: Path) -> dict[str, Any]:
    """读本机 config.json；不存在时返回空配置（Mock 组件不依赖它）。"""
    if not config_path.is_file():
        logger.warning("配置文件不存在：%s（真实检索需要它指向数据仓/索引/模型）", config_path)
        return {}
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def read_env_file(path: Path | str) -> dict[str, str]:
    """解析极简 ``.env``：``KEY=VALUE``，容忍注释、空行、``export`` 前缀与引号。

    不引入 python-dotenv 之类的额外依赖：只需要一个 key，格式也由本仓库自己约定。
    """
    values: dict[str, str] = {}
    target = Path(path)
    if not target.is_file():
        return values
    for line in target.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, raw_value = stripped.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def _resolve_path(raw: str, config_path: Path) -> Path:
    """相对路径按配置文件所在目录解析（不依赖当前工作目录）。"""
    path = Path(raw)
    return path if path.is_absolute() else config_path.parent / path


# ================================================================ 条款号归一


def clause_no_to_index(clause_no: str) -> int | None:
    """规则库条款号 → chunker 的阿拉伯条序号（用于标记去重）。

    规则库字段是裸中文序号（「十八」），偶有「第四条」形态；「未分条（原文无条款号）」
    返回 None。
    """
    text = (clause_no or "").strip()
    if not text or _UNCLAUSED_MARK in text:
        return None
    match = _CLAUSE_NO_PATTERN.match(text)
    if not match:
        return None
    return zh_number_to_int(match.group(1))


def format_clause_label(clause_no: str) -> str:
    """规则库条款号 → 引用展示形态：「十八」→「第十八条」；未分条返回空串。"""
    text = (clause_no or "").strip()
    if not text or _UNCLAUSED_MARK in text:
        return ""
    if text.startswith("第") and text.endswith("条"):
        return text
    return f"第{text}条"


# ================================================================ 命中形状转换


def hit_to_orchestration_hit(hit: Hit, marker: str) -> dict[str, Any]:
    """检索 Hit → 编排图命中 dict（chunk_id=标记，metadata 带渲染层字段别名）。

    ``clause_no`` 是渲染层（``gen.citation.ChunkMeta.from_mapping``）读取的键，而索引
    的字段名是 ``clause``——缺口径就在适配器这层抹平，不在渲染层改。
    """
    metadata = dict(hit.metadata)
    metadata.setdefault("clause_no", metadata.get("clause", ""))
    metadata["source_chunk_id"] = hit.chunk_id
    metadata["origin"] = ORIGIN_RETRIEVAL
    return {"chunk_id": marker, "text": hit.text, "metadata": metadata}


def rule_orchestration_hit(
    rule: RuleRecord, marker: str, *, origin: str = ORIGIN_RULES,
) -> dict[str, Any]:
    """规则库条款 → 命中 dict（溯源字段全部取自规则库，供②段引用解析）。"""
    metadata: dict[str, Any] = {
        "doc_no": rule.doc_no,
        "clause_no": format_clause_label(rule.clause_no),
        "validity": rule.effect_status,
        "level": rule.level,
        "title": rule.doc_title,
        "is_current": rule.is_effective,
        "serial": rule.doc_index,
        "category": rule.doc_category,
        # 键名与 chunker 元数据一致（publish_date）；缺日期时渲染层诚实省略
        "publish_date": rule.doc_date,
        "origin": origin,
    }
    return {"chunk_id": marker, "text": rule.clause_text, "metadata": metadata}


def is_g01g11_carrier(record: RuleRecord) -> bool:
    """是否 G01-G11 禁止用途载体：组号落在 G01-G11 且条款原文含禁止性措辞。

    承接列举项（如「修建楼堂馆所支出」）无「不得/禁止/严禁」字样，不进载体——
    其禁止语义由同组含「不得」的父条（如「专项资金不得用于…建设楼堂馆所…」）覆盖。
    """
    return (
        record.group_id in _G01G11_GROUPS
        and any(word in record.clause_text for word in _NEGATIVE_WORDS)
    )


def dedup_carriers(records: Sequence[RuleRecord]) -> list[RuleRecord]:
    """按条款原文去重，同文保留展示优先级最高（现行有效＋层级更具体）的载体。"""
    best: dict[str, RuleRecord] = {}
    for record in records:
        existing = best.get(record.clause_text)
        if existing is None or display_priority_key(record) < display_priority_key(existing):
            best[record.clause_text] = record
    return sorted(best.values(), key=display_priority_key)


def matched_word_pairs(
    rule_hit: RuleHit,
    concepts: Mapping[str, Sequence[str]] = FORBIDDEN_USE_CONCEPTS,
) -> tuple[tuple[str, str], ...]:
    """把引擎的两侧命中词按**概念组**配对成 ``(描述侧词, 条款侧词)``。

    引擎输出 ``matched_description_terms`` 与 ``matched_terms`` 两列，共同概念组
    （``rule_hit.concept``）下的词两两配对；概念组信息不可用时退回 zip 对齐
    （用空串补位，保证至少一条可读配对）。
    """
    term_concept = {
        term: concept for concept, terms in concepts.items() for term in terms
    }
    pairs: list[tuple[str, str]] = []
    for concept in rule_hit.concept.split("／"):
        description_terms = [
            term for term in rule_hit.matched_description_terms
            if term_concept.get(term) == concept
        ]
        clause_terms = [
            term for term in rule_hit.matched_terms if term_concept.get(term) == concept
        ]
        pairs.extend(
            (description_term, clause_term)
            for description_term in description_terms
            for clause_term in clause_terms
        )
    if not pairs:
        from itertools import zip_longest

        pairs = list(zip_longest(
            rule_hit.matched_description_terms, rule_hit.matched_terms, fillvalue=""))
    return tuple(pairs)


# ================================================================ LLM 适配器


class MockLLM:
    """骨架阶段 LLM 占位：extract/entail/generate 返回 app.pipeline 的合法 JSON 夹具。"""

    def extract(self, description: str) -> str:
        """查询结构化抽取（Mock：固定夹具）。"""
        return MOCK_EXTRACTION_JSON

    def entail_review(
        self, description: str, hits: Sequence[dict[str, Any]], feedback: str | None = None,
    ) -> str:
        """负面条款蕴含复核（Mock：固定夹具；feedback 忽略，不联网）。"""
        return MOCK_ENTAILMENT_JSON

    def generate(
        self,
        description: str,
        extraction_json: str,
        context_blocks: str,
        feedback: str | None,
    ) -> str:
        """①③④段生成（Mock：固定夹具；不联网、不花钱）。"""
        return MOCK_GENERATION_JSON


class QwenLLM:
    """qwen（OpenAI 兼容）适配器骨架：key 只从环境变量／.env 读取，绝不硬编码。"""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        api_key: str | None = None,
        env_path: Path | str = DEFAULT_ENV_PATH,
        client: Any = None,
    ) -> None:
        """:param config: 整份 config.json（取 ``generation`` 段）
        :param api_key: 显式注入（测试用）；None 时读环境变量／.env
        :param env_path: .env 路径
        :param client: 注入 OpenAI 客户端（测试用）；None 时懒创建
        """
        section = (config or {}).get("generation")
        settings: Mapping[str, Any] = section if isinstance(section, Mapping) else {}
        self.model = str(settings.get("model") or "qwen-max")
        self.base_url = str(
            settings.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self.api_key_env = str(settings.get("api_key_env") or "DASHSCOPE_API_KEY")
        # 评测纪律：生成调用一律 temperature=0，配置不得覆盖（手册 §5）
        self.temperature = GENERATION_TEMPERATURE
        self._api_key = api_key
        self._env_path = Path(env_path)
        self._client = client
        self._client_lock = threading.Lock()

    @property
    def api_key(self) -> str:
        """取 API key：显式注入 → 环境变量 → .env；全无则抛清晰错误。"""
        if self._api_key:
            return self._api_key
        found = os.environ.get(self.api_key_env) or read_env_file(self._env_path).get(
            self.api_key_env)
        if not found:
            raise QwenKeyMissingError(
                f"未找到 {self.api_key_env}：请在本机 {self._env_path} 写入 "
                f"{self.api_key_env}=<你的 key>，或导出为同名环境变量后重试。"
                "该 key 已在 .gitignore 中，永不入库。")
        self._api_key = found
        return found

    @property
    def client(self) -> Any:
        """懒创建的 OpenAI 兼容客户端。

        加锁：抽取与提前发出的蕴含复核可能并发首用，不锁会各自建一个客户端
        （结果无害，但白占连接）。
        """
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI  # 延迟导入：骨架阶段不联网、CI 不初始化

                    self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """一次 chat 调用（temperature=0），返回文本内容。"""
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise RealAdapterError("LLM 返回空内容")
        return content

    def extract(self, description: str) -> str:
        """查询结构化抽取（gen.prompts 第一段提示词）。"""
        return self.complete(
            EXTRACTION_SYSTEM_PROMPT,
            render_prompt(EXTRACTION_USER_TEMPLATE, description=description),
        )

    def entail_review(
        self, description: str, hits: Sequence[dict[str, Any]], feedback: str | None = None,
    ) -> str:
        """负面条款蕴含复核（gen.prompts 第二段提示词，条款块带标记与效力）。

        复核对象＝G01-G11 禁止用途载体（origin=negative-list），而非规则命中块——
        规则命中的条款关键词已命中、LLM 再评只做确认；真正的增量在关键词漏掉的
        禁止用途语义，故只喂 G01-G11 载体。
        """
        blocks = render_context_blocks(hits, origin=ORIGIN_NEGATIVE)
        user_prompt = render_prompt(
            NEGATIVE_ENTAILMENT_USER_TEMPLATE,
            description=description,
            clauses=blocks or "（本次没有待复核的负面条款块）",
        )
        if feedback:
            user_prompt += "\n\n" + feedback
        return self.complete(NEGATIVE_ENTAILMENT_SYSTEM_PROMPT, user_prompt)

    def generate(
        self,
        description: str,
        extraction_json: str,
        context_blocks: str,
        feedback: str | None,
    ) -> str:
        """①③④段生成（gen.prompts 第三段提示词；校验反馈作为重试提示追加）。"""
        user_prompt = render_prompt(
            GENERATION_USER_TEMPLATE,
            description=description,
            extraction_json=extraction_json,
            context_blocks=context_blocks or "（无检索上下文）",
        )
        if feedback:
            user_prompt += (
                "\n\n上一轮输出未通过确定性校验，请按以下反馈修正后重新输出完整 JSON：\n"
                + feedback
            )
        return self.complete(GENERATION_SYSTEM_PROMPT, user_prompt)


def render_context_blocks(
    hits: Sequence[dict[str, Any]],
    *,
    origin: str | None = None,
) -> str:
    """把命中 dict 列表拼成提示词上下文块（``[Cn]｜{validity}\n原文（逐字）：…``）。"""
    blocks: list[str] = []
    for hit in hits:
        metadata = hit.get("metadata") or {}
        if origin is not None and metadata.get("origin") != origin:
            continue
        marker = str(hit.get("chunk_id") or "")
        number = marker[2:-1] if marker.startswith("[C") else marker
        blocks.append(CONTEXT_BLOCK_FORMAT.format(
            n=number,
            validity=metadata.get("validity") or "时效不明",
            text=str(hit.get("text") or ""),
        ))
    return "\n\n".join(blocks)


# ================================================================ 真实组件


@dataclass(frozen=True)
class RetrievalPlan:
    """一次描述对应的完整命中计划（retrieve 与 rule_scan 共享，保证标记一致）。"""

    hits: tuple[dict[str, Any], ...]
    negative_hits: tuple[NegativeHit, ...]
    dense_hits: tuple[Hit, ...]
    rule_hits: tuple[RuleHit, ...]
    retrieval: RetrievalResult
    carrier_hits: tuple[dict[str, Any], ...] = ()
    """G01-G11 载体全集（②段蕴含复核的待审对象）。

    与 ``hits`` 的区别：``hits`` 只保证"每个**新**标记都有块"；这里保证"每个**载体**都有一条块"，
    即使它的条款已被检索命中或规则命中覆盖（那种情况复用同一标记、不重复追加进 hits）。
    这两条链路必须分开：载体若只靠 hits 的 origin 过滤取，凡是复用标记的都会被静默漏掉。
    """


def _dense_retrieval_fallback(description: str) -> RetrievalResult:
    """dense_retrieval 关闭时的替代实现：空召回（不编码、不查库）。"""
    return RetrievalResult(query=description, hits=[])


def _rule_match_fallback(description: str) -> MatchResult:
    """rule_scan 关闭时的替代实现：零命中。"""
    return MatchResult(hits=(), description_terms=())


def _entail_fallback(*_args: Any, **_kwargs: Any) -> str:
    """entail_review 关闭时的替代实现：空复核结果（②段无疑似命中）。"""
    return "[]"


def build_llm(config_path: Path | str = DEFAULT_CONFIG_PATH) -> QwenLLM | None:
    """按 config 的 ``generation`` 段装配真实 LLM；配置或 key 不到位返回 ``None``。

    服务与评测共用的唯一装配方（评测侧 eval/real_pipeline 委托此函数）：缺
    generation 段或 key 时**大声告警**而非静默降级——调用方（服务入口）应把
    ``None`` 视为拒启条件，Mock 装配产出的报告不可信、不得对外服务。
    """
    config = _load_config(Path(config_path))
    section = config.get("generation") if isinstance(config, Mapping) else None
    if not isinstance(section, Mapping):
        logger.warning(
            "config.json 缺 generation 段：无法装配真实 LLM（返回 None）")
        return None
    api_key_env = str(section.get("api_key_env") or "DASHSCOPE_API_KEY")
    if not (os.environ.get(api_key_env) or read_env_file(DEFAULT_ENV_PATH).get(api_key_env)):
        logger.warning(
            "环境变量与 %s 均无 %s：无法装配真实 LLM（返回 None）",
            DEFAULT_ENV_PATH, api_key_env)
        return None
    logger.info(
        "LLM 装配：model=%s base_url=%s（key 来自环境变量/%s，不打印）",
        section.get("model"), section.get("base_url"), api_key_env)
    return QwenLLM(config)


#: 命中计划缓存上限（LRU）：同一描述重复提交时检索段秒回；16 条约几十 MB
#: 量级上限，防长驻进程内存缓慢膨胀（plan 内含候选块文本）。
_PLAN_CACHE_MAX = 16

#: 蕴含复核的提示词与引用白名单由「载体清单（标记＋效力＋原文）＋本次全部标记」
#: 决定；这两样逐项相同，提前发出的调用才与图节点自己要发的那次逐字相同。
_ENTAIL_REPLAY_WAIT = 300.0
"""图节点等提前调用出结果的上限（秒）：覆盖「至多三次调用＋重试」的常态；
超时即放弃回放改现调——只为防网络挂死拖住请求，常态下不会走到。"""


@dataclass
class _EntailReplay:
    """一次描述的蕴含复核 LLM 调用回放记录（检索开跑前提前发出的调用所产出）。

    ``attempts``：反馈文本（``None``＝首轮）→ 模型原始输出。键用反馈文本而不是
    轮次号——反馈是「此前全部输出＋解析结果」的确定性函数，反馈对得上，说明此前
    的调用序列与图节点本来要走的那条逐字相同，回放才成立；对不上就不回放、改现调。
    """

    signature: tuple
    carriers: tuple[dict[str, Any], ...]
    attempts: dict[str | None, str] = field(default_factory=dict)
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, feedback: str | None, raw: str) -> None:
        with self.lock:
            self.attempts[feedback] = raw

    def replay(self, feedback: str | None) -> str | None:
        """取与该反馈对应的那次调用结果；还没出结果就等提前调用结束再取一次。"""
        with self.lock:
            if feedback in self.attempts:
                return self.attempts[feedback]
        self.done.wait(_ENTAIL_REPLAY_WAIT)
        with self.lock:
            return self.attempts.get(feedback)


def _now_iso() -> str:
    """本地时区 ISO 时间戳（预热状态记录用；与 app/tasks.py 口径一致）。"""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _build_url_map(config: dict[str, Any], config_path: Path) -> dict[str, dict[str, str]]:
    """文号 → {title, url}（registry 原文URL；引用对照卡的可点开链接来源）。

    失败容忍：注册表缺失/损坏只损失链接（引用卡其余字段来自 ChunkMeta），
    记 warning 不阻断装配。首个同文号记录生效，后到不覆盖。
    """
    try:
        data_repo = Path(_resolve_path(str(config.get("data_repo") or ""), config_path))
        registry_rel = str(config.get("registry_path") or "00_工作区/registry.json")
        registry_path = (data_repo / registry_rel) if data_repo.is_dir() \
            else _resolve_path(registry_rel, config_path)
        with open(registry_path, encoding="utf-8") as fh:
            records = json.load(fh)
        mapping: dict[str, dict[str, str]] = {}
        for rec in records if isinstance(records, list) else []:
            if not isinstance(rec, dict):
                continue
            doc_no = str(rec.get("文号") or "").strip()
            if not doc_no or doc_no in mapping:
                continue
            mapping[doc_no] = {
                "title": str(rec.get("标题") or ""),
                "url": str(rec.get("原文URL") or ""),
            }
        logger.info("registry 原文URL 映射：%d 个文号", len(mapping))
        return mapping
    except Exception:  # noqa: BLE001 - 链接缺失不阻断服务
        logger.warning("registry 原文URL 映射构建失败（引用卡将不带链接）", exc_info=True)
        return {}


class RealComponents:
    """真实检索＋真实规则扫描的组件集（LLM 默认 Mock，可注入 QwenLLM）。"""

    def __init__(
        self,
        config_path: Path | str = DEFAULT_CONFIG_PATH,
        *,
        retriever: Any = None,
        retriever_plain: Any = None,
        matcher: Any = None,
        llm: MockLLM | QwenLLM | None = None,
    ) -> None:
        """:param config_path: 本机 config.json（数据仓/索引/embedding 路径）
        :param retriever: 注入检索器（时效过滤开启态；测试用）；None 时按配置装配真实 DenseRetriever
        :param retriever_plain: 注入"无时效过滤"检索器（temporal_filter 消融组用）；
            None 且真实检索器带 config 时自动构造同 backend 的关闭时效变体
        :param matcher: 注入规则匹配器（测试用）；None 时从数据仓规则库装配
        :param llm: LLM 组件；None 用 :class:`MockLLM`
        """
        self._config_path = Path(config_path)
        self._config = _load_config(self._config_path)
        self._llm = llm if llm is not None else MockLLM()
        # 「QwenLLM」或「MockLLM」——runner 据此输出诚实的 pipeline 文案（勿删）。
        self.llm_backend = type(self._llm).__name__
        self._plans: dict[str, RetrievalPlan] = {}
        # 蕴含复核的提前调用记录（键与命中计划相同）；单独一把锁——它会被请求线程、
        # 图线程与提前调用线程三方读写，且不能与持锁跑完整检索的 _plan_lock 互等。
        self._entail_replays: dict[str, _EntailReplay] = {}
        self._entail_lock = threading.Lock()
        # 图的 retrieve 与 rule_scan 两个分支是**并发执行**的（LangGraph 线程池）。
        # 没有这把锁时两路会各自算一遍命中计划：既重复跑一次模型编码，
        # 更严重的是两路可能拿到不同批的标记（[Cn] 编号不一致 → ②段引用错位）。
        self._plan_lock = threading.Lock()
        # 消融状态（任务B）：默认 None＝全开；由 RealPipeline.configure 显式注入，
        # 不依赖 contextvar 跨线程继承（LangGraph 并行分支的确定性要求）。
        self._switches: AblationSwitches | None = None
        self._trace: SwitchTrace | None = None

        building_retriever = retriever is None
        building_matcher = matcher is None
        if building_retriever or building_matcher:
            self._ensure_files()
        self._retriever = retriever if retriever is not None else _build_retriever(self._config)
        self._matcher = (
            matcher if matcher is not None else _build_matcher(self._config_path))
        if building_retriever:
            total = _safe_count(self._retriever)
            if total == 0:
                raise RealAdapterError(
                    "检索集合为空：persist_dir 可能指错目录（Chroma 会自动建空集合、"
                    "count 读成 0，不报错）。请先用 scripts/verify_index.py 核对索引。")
        self._retriever_plain = self._build_plain_retriever(retriever_plain)
        # 消融接线（任务B）：实例级 gated 包装——显式 source 优先于 contextvar，
        # 保证 bypass 记录与跳过行为在 LangGraph 线程里同样确定。
        self._dense_retrieve = gated(
            "dense_retrieval", fallback=_dense_retrieval_fallback,
            stage="retrieve.dense", source=self._ablation_source)(self._dense_retrieve_impl)
        self._rule_match = gated(
            "rule_scan", fallback=_rule_match_fallback,
            stage="rules.scan", source=self._ablation_source)(self._rule_match_impl)
        self._extract = gated(
            "query_decomposition", fallback=lambda _description: _EMPTY_EXTRACTION_JSON,
            stage="parse.extract", source=self._ablation_source)(self._extract_impl)
        self._entail = gated(
            "entail_review", fallback=_entail_fallback,
            stage="entail.review", source=self._ablation_source)(self._entail_impl)
        # 引用对照卡的原文链接映射（失败容忍，缺了只是卡上没有链接）
        self.url_map = _build_url_map(self._config, self._config_path)

    def _build_plain_retriever(self, retriever_plain: Any) -> Any:
        """无时效过滤的检索器变体：注入优先；混合检索器共享 BM25 索引重建。"""
        if retriever_plain is not None:
            return retriever_plain
        if isinstance(self._retriever, _HybridPipelineRetriever):
            # A5：时效消融变体复用同一份 BM25 索引（重建只换配置，不二次分词）。
            return self._retriever.rebuild(temporal=False)
        base_config = getattr(self._retriever, "config", None)
        if base_config is None or not hasattr(base_config, "enable_temporal_filter"):
            return self._retriever  # 注入的假检索器无配置：复用同对象（行为不变）
        return DenseRetriever(
            self._retriever.embedder, self._retriever.backend,
            _dc_replace(base_config, enable_temporal_filter=False))

    # —— 消融状态（任务B）——
    def set_ablation(
        self, switches: AblationSwitches, trace: SwitchTrace | None = None,
    ) -> None:
        """显式注入消融开关与 trace（评测跑批入口）；覆盖此前状态。"""
        self._switches = switches
        self._trace = trace if trace is not None else SwitchTrace()

    def ablation_state(self) -> tuple[AblationSwitches, SwitchTrace] | None:
        """当前消融状态；未注入时返回 ``None``（语义＝全开、走 contextvar）。"""
        if self._switches is None:
            return None
        return (self._switches, self._trace)

    def _ablation_source(self) -> tuple[AblationSwitches, SwitchTrace] | None:
        """gated 的显式来源：有注入就返回，让 gated 不依赖 contextvar。"""
        return self.ablation_state()

    # —— 就绪检查（文件级；报错带可操作提示）——
    def _ensure_files(self) -> None:
        index_section = self._config.get("index") or {}
        persist = _resolve_path(
            str(index_section.get("persist_dir") or ".chroma"), self._config_path)
        if not (persist / "chroma.sqlite3").is_file():
            raise RealAdapterError(
                f"未找到真实索引：{persist}/chroma.sqlite3 不存在。"
                "先把 kelier1 的 .chroma/ 解压到 config 的 persist_dir（索引不入 git）。")
        embedding = self._config.get("embedding") or {}
        model_dir = _resolve_path(
            str(embedding.get("model_dir") or "models/Qwen3-Embedding-0.6B"), self._config_path)
        if not (model_dir / "config.json").is_file():
            raise RealAdapterError(
                f"未找到 embedding 模型：{model_dir}/config.json 不存在。"
                "按手册从 ModelScope 下载 Qwen/Qwen3-Embedding-0.6B 到该目录（权重不入 git）。")

    # —— 计划（描述 → 命中＋②段）——
    def _negative_carriers(self) -> list[RuleRecord]:
        """现行有效的 G01-G11 禁止用途载体（含禁止性措辞，按原文去重）。"""
        records = [
            r for r in self._matcher.store.valid_records() if is_g01g11_carrier(r)]
        return dedup_carriers(records)

    @staticmethod
    def _plan_key(description: str, state: tuple[AblationSwitches, SwitchTrace] | None) -> str:
        """计划缓存键：描述＋消融签名（评测/消融换开关自动换键）。"""
        signature = repr(state[0]) if state is not None else "default"
        return (description or "").strip() + "‖" + signature

    def _plan(self, description: str) -> RetrievalPlan:
        """计算（或复用）一次描述的命中计划；加锁保证并发分支共享同一计划。"""
        state = self.ablation_state()
        key = self._plan_key(description, state)
        text = (description or "").strip()
        with self._plan_lock:
            cached = self._plans.get(key)
            if cached is not None:
                # LRU：命中挪到队尾（dict 没有 move_to_end，用 pop＋重插等价实现）
                self._plans[key] = self._plans.pop(key)
                return cached
            # 缓存键只用来做键：送进检索与规则匹配的必须是描述原文。键尾的
            # 「‖签名」一旦跟着进查询，重排分数就偏离 τ 的标定口径。
            plan = self._compute_plan(text)
            self._plans[key] = plan
            while len(self._plans) > _PLAN_CACHE_MAX:  # 防御性上限（正常由 reset 清空）
                oldest = next(iter(self._plans))
                self._plans.pop(oldest)
            return plan

    def _compute_plan(self, description: str) -> RetrievalPlan:
        """真正的计划计算（只在持锁期间调用，不自行读写缓存）。"""
        # 任务B：稠密检索与规则匹配经 gated 执行——开关关闭时真跳过（不编码/不扫库）
        # 并记 bypass；temporal_filter 在 _dense_retrieve_impl 内部选择检索器变体。
        retrieval = self._dense_retrieve(description)
        match = self._rule_match(description)
        plan = self._assemble_plan(description, retrieval, match)
        logger.info(
            "命中计划：[%d 块稠密 + %d 条规则 + %d 项 G01-G11 载体]；%s",
            len(retrieval.hits), len(match.hits), len(plan.carrier_hits), retrieval.summary())
        return plan

    def _assemble_plan(
        self, description: str, retrieval: RetrievalResult, match: MatchResult,
    ) -> RetrievalPlan:
        """由「稠密命中＋规则命中」分配标记并组装计划（纯计算，不触发检索）。"""
        hits: list[dict[str, Any]] = []
        # 同一 (文件序号, 条序号) 在真实索引里可能对应**多个不同原文的分块**（实测数千组），
        # 因此不能只留一个标记——复用时必须挑「原文确实覆盖该规则条款」的那块（issue #52）。
        dense_candidates: dict[tuple[int, int], list[tuple[str, str]]] = {}
        for index, hit in enumerate(retrieval.hits, start=1):
            marker = f"[C{index}]"
            serial = hit.metadata.get("serial")
            clause_index = hit.metadata.get("clause_index")
            if isinstance(serial, int) and isinstance(clause_index, int) and clause_index >= 0:
                dense_candidates.setdefault((serial, clause_index), []).append(
                    (marker, hit.text or ""))
            hits.append(hit_to_orchestration_hit(hit, marker))

        def covering_dense_marker(
            doc_index: int, clause_index: int | None, clause_text: str,
        ) -> str | None:
            """找出原文覆盖该条款文本的稠密块标记；没有就返回 None（绝不复用不覆盖的块）。

            复用稠密标记的前提是「②段引用的那个块里找得到规则条文」，否则用户对照原文会看到
            条款号对得上、正文对不上（issue #52：实测 25 次复用里有 3 次引用块不含规则原文）。
            """
            if clause_index is None or not clause_text:
                return None
            for marker, text in dense_candidates.get((doc_index, clause_index), ()):
                if clause_text in text:
                    return marker
            return None

        negative_hits: list[NegativeHit] = []
        seen_negative: set[tuple[str, tuple[tuple[str, str], ...]]] = set()
        # 键带上条款原文：同一 (文件, 条款号) 下可能有多个款级子块（不同原文），
        # 只用 (文件, 条款号) 作键会让后一个静默共用前一个标记、整块丢失（issue #48）。
        text_markers: dict[tuple[int, str, str], str] = {}
        next_index = len(retrieval.hits) + 1
        for rule_hit in match.hits:
            rule = rule_hit.rule
            clause_index = clause_no_to_index(rule.clause_no)
            marker = covering_dense_marker(rule.doc_index, clause_index, rule.clause_text)
            rule_key = (rule.doc_index, rule.clause_no, rule.clause_text)
            if marker is None:
                marker = text_markers.get(rule_key)
            if marker is None:
                marker = f"[C{next_index}]"
                next_index += 1
                text_markers[rule_key] = marker
                hits.append(rule_orchestration_hit(rule, marker))
            words = matched_word_pairs(rule_hit)
            signature = (marker, words)
            # 同一条款常被多条规则记录引用（如承接列举行各自成条），
            # 完全相同的（标记＋命中词）只保留一条，避免②段出现重复行。
            if signature in seen_negative:
                continue
            seen_negative.add(signature)
            negative_hits.append(NegativeHit(
                citation=marker,
                hit_type=HIT_RULE,
                matched_words=words,
            ))

        # G01-G11 禁止用途载体：给②段蕴含复核的待审条款（origin=negative-list，
        # 不参与①段生成）。含禁止性措辞＋按原文去重 → ~11-30 项，一次 LLM 调用。
        carrier_hits: list[dict[str, Any]] = []
        for carrier in self._negative_carriers():
            carrier_key = (carrier.doc_index, carrier.clause_no, carrier.clause_text)
            marker = text_markers.get(carrier_key)
            if marker is None:
                marker = f"[C{next_index}]"
                next_index += 1
                text_markers[carrier_key] = marker
                hits.append(rule_orchestration_hit(carrier, marker, origin=ORIGIN_NEGATIVE))
            # 复用标记（该条款已被检索/规则命中覆盖）时只进复核清单，不重复追加进 hits
            carrier_hits.append(
                rule_orchestration_hit(carrier, marker or "", origin=ORIGIN_NEGATIVE))

        plan = RetrievalPlan(
            hits=tuple(hits),
            negative_hits=tuple(negative_hits),
            dense_hits=tuple(retrieval.hits),
            rule_hits=tuple(match.hits),
            retrieval=retrieval,
            carrier_hits=tuple(carrier_hits),
        )
        return plan

    # —— 蕴含复核提前发出（与检索并行）——
    @staticmethod
    def _entail_signature(plan: RetrievalPlan) -> tuple:
        """蕴含复核提示词与引用白名单的决定因素：载体清单（标记＋效力＋原文）＋全部标记。

        预判计划与最终计划的这个签名逐项相同，提前发出的那次调用才与图节点本来要
        发的那次逐字相同（提示词相同、引用白名单相同 → 解析与重试序列也相同）。
        """
        carriers = tuple(
            (hit["chunk_id"], hit["metadata"].get("validity") or "时效不明", str(hit["text"]))
            for hit in plan.carrier_hits)
        return carriers, frozenset(hit["chunk_id"] for hit in plan.hits)

    def _expected_dense_count(self) -> int:
        """过质量门时稠密命中有几块（＝``top_k_out``）；未装重排时退回检索器的 top_k。"""
        runner = getattr(self._retriever, "_gate_runner", None)
        if runner is not None:
            return int(runner.config.top_k_out)
        hybrid = getattr(self._retriever, "_hybrid", None)
        if hybrid is not None:
            return int(hybrid.config.top_k)
        return int(getattr(getattr(self._retriever, "config", None), "top_k", 0) or 0)

    def _provisional_plan(self, description: str) -> RetrievalPlan:
        """按「稠密恰好取满、且没有规则条款被稠密块覆盖」预判的标记分配。

        载体标记排在稠密标记与规则命中标记之后，本来要等重排出结果才定得下来——
        而重排正是最耗时的一段。绝大多数请求过质量门时稠密恰为 ``top_k_out`` 块，
        据此提前分配；检索完成后再逐项核对（见 :meth:`_entail_impl`）。
        """
        blank = RetrievalResult(query=description, hits=tuple(
            Hit(chunk_id=f"provisional-{index}", text="", score=0.0, distance=1.0, metadata={})
            for index in range(self._expected_dense_count())))
        return self._assemble_plan(description, blank, self._rule_match(description))

    def prime(self, description: str) -> None:
        """检索开跑前先把蕴含复核的 LLM 调用发出去，让它与检索、重排并行。

        蕴含复核只吃「描述＋G01-G11 载体清单」，不依赖检索结果，却一直排在检索
        之后串行执行（约半分钟，带反馈重试时更久）。这里按预判标记提前发出同一次
        调用并逐轮记录输出；图节点跑到蕴含复核时，标记对得上就直接回放。预判与
        最终计划不一致时提前发出的那份作废、节点照旧现调——所以提示词、解析口径
        与重试序列都不因此改变，只是把等待挪到了检索背后。
        """
        text = (description or "").strip()
        if not text:
            return
        state = self.ablation_state()
        if state is not None and not state[0].is_enabled("entail_review"):
            return  # 开关关闭时图节点拿到的是空复核结果，不必提前调用
        key = self._plan_key(text, state)
        with self._entail_lock:
            if key in self._entail_replays:
                return  # 同一描述已提前发过（含重复提交命中记录）
            provisional = self._provisional_plan(text)
            replay = _EntailReplay(
                signature=self._entail_signature(provisional), carriers=provisional.carrier_hits)
            self._entail_replays[key] = replay
            while len(self._entail_replays) > _PLAN_CACHE_MAX:
                self._entail_replays.pop(next(iter(self._entail_replays)))
        threading.Thread(
            target=self._run_entail_replay, args=(text, replay),
            name="entail-replay", daemon=True).start()
        logger.info(
            "蕴含复核提前发出：载体 %d 项（与检索并行；标记待检索完成后核对）",
            len(replay.carriers))

    def _run_entail_replay(self, description: str, replay: _EntailReplay) -> None:
        """提前调用线程体：按图节点同样的口径调用、解析、带反馈重试，逐轮记录输出。"""
        allowed = replay.signature[1]
        feedback: str | None = None
        try:
            for _ in range(MAX_RETRIES + 1):
                raw = self._llm.entail_review(description, replay.carriers, feedback)
                replay.record(feedback, raw)
                try:
                    parse_entailments(sanitize_entailment_text(raw), allowed=allowed)
                except SchemaError as exc:
                    feedback = entail_retry_feedback(exc)
                    continue
                return
            logger.warning("蕴含复核提前调用重试耗尽（记录保留，图节点各轮按反馈回放）")
        except Exception:  # noqa: BLE001 - 提前调用失败不影响体检：图节点会现调
            logger.warning("蕴含复核提前调用未完成（图节点将现调）", exc_info=True)
        finally:
            replay.done.set()

    # —— 编排图回调 ——
    def retrieve(self, description: str, extraction: Any) -> tuple[dict[str, Any], ...]:
        """编排图检索回调：真稠密检索（top-k，时效硬过滤默认开）。"""
        return self._plan(description).hits

    def rule_scan(self, description: str) -> tuple[NegativeHit, ...]:
        """编排图规则回调：真负面清单全量扫描（确定性，无 LLM）。"""
        return self._plan(description).negative_hits

    # —— 可消融模块的执行函数（任务B：gated 包装在 __init__ 里以实例属性生效）——
    def _dense_retrieve_impl(self, description: str) -> RetrievalResult:
        """稠密检索执行体：按 temporal_filter 开关选用"有时效/无时效"检索器变体。"""
        use_plain = (
            self._switches is not None
            and not self._switches.is_enabled("temporal_filter"))
        if use_plain and self._trace is not None:
            self._trace.record("temporal_filter", "retrieve.temporal")
        retriever = self._retriever_plain if use_plain else self._retriever
        return (
            retriever.retrieve(description)
            if description else RetrievalResult(query="", hits=[]))

    def _rule_match_impl(self, description: str) -> MatchResult:
        """规则扫描执行体：负面清单全量确定性匹配。"""
        return (
            self._matcher.match(description)
            if description else MatchResult(hits=(), description_terms=()))

    def _extract_impl(self, description: str) -> str:
        """查询结构化抽取执行体（LLM 第一段）。"""
        return self._llm.extract(description)

    def _entail_impl(
        self, description: str, hits: Sequence[dict[str, Any]], feedback: str | None = None,
    ) -> str:
        """②段蕴含复核：喂 **G01-G11 载体全集**（而不是"hits 里 origin=negative-list 的那些块"）。

        两者不等价：若某载体的条款已被稠密检索或规则命中覆盖，适配器会复用它已有的标记、
        不再追加新块，于是它不会以 origin=negative-list 出现在 hits 里——只按 hits 过滤就会把它
        静默漏掉（issue #48）。故这里显式取计划里的载体全集。

        若 :meth:`prime` 已为这条描述提前发出调用，且最终计划的标记与预判逐项一致，
        直接回放那一轮的输出（与现调逐字等价）；否则现调。
        """
        plan = self._plan(description)
        replay = self._entail_replays.get(self._plan_key(description, self.ablation_state()))
        if replay is not None and replay.signature == self._entail_signature(plan):
            waited = time.monotonic()
            raw = replay.replay(feedback)
            if raw is not None:
                logger.info("蕴含复核回放提前发出的调用（本轮等待 %.1f 秒）",
                            time.monotonic() - waited)
                return raw
            logger.warning("提前发出的蕴含复核记录不含本轮，改现调")
        elif replay is not None:
            logger.info("预判标记与最终命中计划不一致，蕴含复核改现调")
        return self._llm.entail_review(description, plan.carrier_hits, feedback)

    def _generate(
        self,
        description: str,
        extraction_json: str,
        context_blocks: str,
        feedback: str | None,
    ) -> str:
        """生成回调：上下文块优先用调用方给的；为空时用本组件命中计划兜底。"""
        blocks = context_blocks or self.context_blocks(description)
        return self._llm.generate(description, extraction_json, blocks, feedback)

    def context_blocks(self, description: str) -> str:
        """按命中计划拼生成上下文（``[Cn]｜有效性\n原文（逐字）：…``）。

        只喂**检索命中**与**规则命中**：G01-G11 载体（``origin=negative-list``）只服务
        ②段蕴含复核，不进①③④段生成的提示词——否则禁止性条款会被当成「适用政策」喂给
        生成模型，既污染①段的语义口径，也白白放大上下文体积。
        """
        hits = [
            hit for hit in self._plan(description).hits
            if hit["metadata"].get("origin") != ORIGIN_NEGATIVE
        ]
        return render_context_blocks(hits)

    def components(self) -> OrchestrationComponents:
        """暴露编排图五回调（检索/规则为真，LLM 由注入决定）。

        每个回调先经 _stage_wrapped 报告阶段（线程本地监听器，run() 设置），
        再执行原实现——语义逐字节不变，只多了一次进度通知。
        """
        return OrchestrationComponents(
            extract=_stage_wrapped("解析", self._extract),
            retrieve=_stage_wrapped("检索与规则比对", self.retrieve),
            rule_scan=_stage_wrapped("检索与规则比对", self.rule_scan),
            entail_review=_stage_wrapped("蕴含复核", self._entail),
            generate=_stage_wrapped("生成与校验", self._generate),
            url_map=self.url_map or None,
        )

    def retrieval_summary(self, description: str) -> str:
        """检索摘要（CLI 输出样例用）。"""
        return self._plan(description).retrieval.summary()

    def reset_plans(self) -> None:
        """清空命中计划缓存与蕴含复核提前调用记录（预热前调用；run 不再整体清空，见 #125）。"""
        with self._plan_lock:
            self._plans.clear()
        with self._entail_lock:
            self._entail_replays.clear()


class RealCheckupPipeline:
    """真实适配器管线：真检索＋真规则＋（默认 Mock）LLM，实现 CheckupPipeline 协议。"""

    #: 阶段进度能力标记：_execute_checkup 据此决定是否传 progress_cb
    #: （Mock/测试桩无此属性＝旧两参调用路径，零改动兼容）。
    stage_aware = True

    #: 轮询预计耗时提示（秒；UX 参考值非承诺）。2C4G 服务器 2026-12-13 实测：
    #: 蕴含复核提前并行（#138）＋质量门增量重试（#139）后，同例热态 170–187
    #: 秒/例（含生成重试例）——按 180 秒校准（旧值 240 对应提速前 191–251 秒
    #: 口径），客户端据此展示「预计约 3 分钟」。
    estimated_seconds = 180

    #: 预热用的最小项目描述：走与真实请求完全相同的命中计划路径（嵌入→Chroma→
    #: BM25→融合→重排→质量门），把 1.2G 嵌入与 2.2G 重排权重页进内存。零 API 调用。
    WARMUP_DESCRIPTION = "某村开展农村人居环境整治，新建公厕并改造户厕，配套购置吸污车。"

    def __init__(
        self,
        config_path: Path | str | None = DEFAULT_CONFIG_PATH,
        *,
        llm: MockLLM | QwenLLM | None = None,
        components: RealComponents | None = None,
    ) -> None:
        """装配管线；``components`` 可注入（测试用）。"""
        # RealPipeline 默认 config_path=None，回落仓库根默认 config.json——
        # 显式 None 会覆盖本方法签名默认值，导致 Path(None) 崩（eval --pipeline real 首跑发现）。
        if config_path is None:
            config_path = DEFAULT_CONFIG_PATH
        self.components = components or RealComponents(config_path, llm=llm)
        # 预热状态（prewarm）：not_started → warming → ready | failed。字段由
        # warm_up() 原地更新；health_info 仅在预热启动后如实追加，未启动不硬造。
        self.warmup: dict[str, Any] = {
            "status": "not_started", "started_at": None, "elapsed_ms": None, "error": None,
        }

    def warm_up(self, description: str | None = None) -> dict[str, Any]:
        """启动预热：跑一次最小命中计划，把两套模型权重与词表页进物理内存。

        与真实请求走**完全相同**的检索路径，输出与不预热逐字节一致——预热只是
        把首例本来要付的加载时间提前到启动期支付（服务器实测：懒加载时重启后
        第一例 544 秒，且被质量门二次重试放大；预热后首例≈热态耗时）。全程
        零 LLM 调用（零 API 成本）。
        """
        target = description or self.WARMUP_DESCRIPTION
        self.warmup.update(
            status="warming", started_at=_now_iso(), elapsed_ms=None, error=None)
        logger.info("预热开始：以最小命中计划加载嵌入/重排权重（零 API 调用）")
        started = time.monotonic()
        try:
            self.components.reset_plans()
            plan = self.components._plan(target)  # noqa: SLF001 - 同包预热，走产线路径
            elapsed = int((time.monotonic() - started) * 1000)
            self.warmup.update(status="ready", elapsed_ms=elapsed)
            logger.info(
                "预热完成：%d 块稠密＋%d 条规则命中，耗时 %.1f 秒（权重已驻留内存）",
                len(plan.dense_hits), len(plan.rule_hits), elapsed / 1000)
        except Exception as exc:  # noqa: BLE001 - 预热失败不致命：服务继续可用
            self.warmup.update(
                status="failed",
                elapsed_ms=int((time.monotonic() - started) * 1000),
                error=str(exc)[:200])
            logger.exception("预热失败（服务继续可用，首例将自行承担加载耗时）")
        return dict(self.warmup)

    @property
    def name(self) -> str:
        """管线名（CI/接口层观察用）。"""
        llm = self.components._llm  # noqa: SLF001 - 同包内读取注入的 LLM 类型做命名
        return "real-retrieval-qwen-llm" if isinstance(llm, QwenLLM) else "real-retrieval-mock-llm"

    def run(self, description: str, progress_cb=None) -> PipelineResult:
        """输入项目描述 → 四段式报告（真检索＋真规则＋LLM 组件）。

        ``progress_cb(stage: str)``：可选阶段进度回调（解析/检索/规则扫描/
        蕴含复核/生成与校验），线程本地生效——单 worker 下只影响本请求线程，
        不传时行为与旧签名完全一致。
        """
        started = time.monotonic()
        # 缓存不再整体清空：键＝描述＋消融签名，跨描述/跨开关天然隔离，
        # 同描述重复提交命中缓存检索段秒回（LRU 上限收缩在 _plan 插入处）。
        if progress_cb is not None:
            set_stage_listener(progress_cb)
        try:
            # 蕴含复核不依赖检索结果：先把它发出去，与检索、重排并行（见 prime）。
            prime = getattr(self.components, "prime", None)
            if callable(prime):
                prime(description)
            graph = build_checkup_graph(self.components.components())
            state = self.components.ablation_state()
            if state is not None:
                # 任务B：显式开关经 ablation_context 重进上下文——主线程与图内线程
                # 都从这份确定状态派生（gated 的显式 source 同样可用，双保险）。
                with ablation_context(*state):
                    final = graph.invoke({"description": description})
            else:
                final = graph.invoke({"description": description})
        finally:
            if progress_cb is not None:
                set_stage_listener(None)
        elapsed = int((time.monotonic() - started) * 1000)
        return PipelineResult(
            report=final["report"],
            rendered_text=final["rendered_text"],
            degraded=final["degraded"],
            attempts=final["attempts"],
            failed_sections=final["failed_sections"],
            elapsed_ms=elapsed,
            entail_failed=bool(final.get("entail_failed", False)),
            citations=dict(final.get("citations", {})),
        )

    def health_info(self) -> dict[str, Any]:
        """服务健康检查附加信息（/health 合并返回；检索口径与装配事实如实上报）。

        ``index_chunks`` 取检索后端集合块数（与 scripts/verify_index 同源口径）；
        ``hybrid_enabled`` 是本进程**实际生效**的检索口径（读装配时的配置，
        R0 回退闸门的观察窗口）；``llm_backend`` 诚实区分真调用与 Mock。
        """
        count = _safe_count(self.components._retriever)  # noqa: SLF001 - 同包读装配产物
        retrieval = self.components._config.get("retrieval") or {}  # noqa: SLF001
        info: dict[str, Any] = {
            "index_chunks": count,
            "hybrid_enabled": bool(retrieval.get("hybrid_enabled", True)),
            "llm_backend": self.components.llm_backend,
        }
        if self.warmup["status"] != "not_started":
            # 预热一旦启动就在 /health 如实上报；未启动不硬造字段（骨架形状纪律）。
            info["warmup_status"] = self.warmup["status"]
            if self.warmup["elapsed_ms"] is not None:
                info["warmup_elapsed_ms"] = self.warmup["elapsed_ms"]
        return info


# ================================================================ 装配辅助


class _HybridPipelineRetriever:
    """HybridRetriever → 管线检索契约适配（A5＋A7）。

    管线下游只认 ``retrieve(query) → RetrievalResult`` 与 ``backend.count()``；
    融合命中透传 :attr:`~rag.hybrid.FusedHit.hit`（chunk_id/metadata/text 契约
    不变），下游零改动。时效消融变体经 :meth:`rebuild` 共享同一份 BM25 索引
    （重建只换配置，不重复全量分词）。``gate_runner`` 为 A7 质量门
    （Cross-Encoder 重排＋τ 门＋扩池重试），装配后检索流程变为
    「融合取候选 → 重排 → τ 门 → 不过门按 A11 诚实降级为未覆盖」。
    """

    def __init__(
        self, hybrid: Any, source_config: Mapping[str, Any], sparse: Any,
        gate_runner: Any = None,
    ) -> None:
        self._hybrid = hybrid
        self.source_config = source_config
        self._sparse = sparse
        self._gate_runner = gate_runner

    @property
    def backend(self) -> Any:
        """稠密一路的 Chroma 后端（_safe_count 读集合块数用）。"""
        return getattr(self._hybrid.dense, "backend", None)

    def rebuild(self, *, temporal: bool) -> _HybridPipelineRetriever:
        """以另一档时效开关重建变体（复用 BM25 索引与稠密 embedder/backend 实例）。

        稠密一路**不重新构造**：复用 embedder/backend、只换时效开关的配置——
        重新 build_retriever 会二次加载 embedding 模型并新建 Chroma client，
        且在无索引环境（CI）触发空集合护栏炸测试（预审实证：PR 分支 CI 红、
        本机带真索引所以绿——正是 #87 堵过的「环境绿」假象）。
        """
        base = self._hybrid.dense
        dense = base
        embedder = getattr(base, "embedder", None)
        backend = getattr(base, "backend", None)
        base_config = getattr(base, "config", None)
        if embedder is not None and backend is not None and base_config is not None:
            from rag.retriever import DenseRetriever

            dense = DenseRetriever(
                embedder, backend,
                _dc_replace(base_config, enable_temporal_filter=temporal))
        return _build_hybrid(
            self.source_config, temporal=temporal, dense=dense,
            sparse=self._sparse, gate_runner=self._gate_runner)

    def retrieve(self, query: str) -> Any:
        if not query:
            return RetrievalResult(query="", hits=[])
        # 时效语义如实合成：hybrid 把时效按路内部应用（掩码），HybridResult.where
        # 不携带——这里按 HybridConfig 的开关合成出等价的 where，
        # 让 RetrievalResult.summary() 的「时效过滤已开/已关」标签与实际一致。
        temporal = bool(getattr(self._hybrid.config, "enable_temporal_filter", True))
        where = {"is_current": True} if temporal else {}
        if self._gate_runner is None:
            result = self._hybrid.retrieve(query)
            return RetrievalResult(
                query=result.query,
                hits=[fused.hit for fused in result.hits],
                where=where,
            )
        # A7：融合取候选 → 重排 → τ 门 → 降级重试；不过门按 A11 诚实降级为
        # 未覆盖（空命中），诊断信息走日志，绝不把低置信候选当依据输出。
        rer = self._gate_runner.run(
            query,
            lambda n: [fused.hit
                       for fused in self._hybrid.retrieve(query, top_k=n).hits],
        )
        if not rer.gate.passed:
            logger.warning(
                "检索质量门未过：top_score=%s τ=%s（%s）——①段按未覆盖诚实降级",
                getattr(rer.gate, "top_score", None),
                getattr(rer.gate, "tau", None),
                getattr(rer.gate, "reason", ""))
            return RetrievalResult(query=query, hits=[], where=where)
        return RetrievalResult(
            query=query,
            hits=[reranked.hit for reranked in rer.hits],
            where=where,
        )


def _with_temporal(config: Mapping[str, Any], temporal: bool) -> dict[str, Any]:
    """把时效开关同时落到 retrieval 与 hybrid 两段。

    两处开关不一致会让消融出现「稀疏侧放开了、稠密侧还锁着」的假对照
    （rag/hybrid.py 的 _sync_dense_temporal 会兜底对齐，这里从源头就写对）。
    """
    cfg = {**dict(config or {})}
    cfg["retrieval"] = {
        **(cfg.get("retrieval") or {}), "enable_temporal_filter": temporal}
    cfg["hybrid"] = {
        **(cfg.get("hybrid") or {}), "enable_temporal_filter": temporal}
    return cfg


def _build_hybrid(
    config: Mapping[str, Any],
    *,
    temporal: bool = True,
    sparse: Any = None,
    dense: Any = None,
    gate_runner: Any = None,
) -> _HybridPipelineRetriever:
    """装配 A5 混合检索（BM25＋稠密 RRF）＋A7 质量门，适配为管线检索契约。

    BM25 语料直接取自 Chroma 已入库块（与稠密一路共用同一份存储，候选池
    严格一致——重新分块会引入与索引不同步的漂移）；BM25 索引构建一次，
    时效消融变体共享（省去二次全量分词）。``dense``／``gate_runner`` 为
    测试注入点。
    """
    from rag.hybrid import BM25Index, HybridConfig, HybridRetriever
    from rag.retriever import build_retriever

    cfg = _with_temporal(config, temporal)
    dense = dense if dense is not None else build_retriever(cfg)
    backend = getattr(dense, "backend", None)
    total = backend.count() if hasattr(backend, "count") else -1
    if total == 0:
        raise RealAdapterError(
            "检索集合为空：persist_dir 可能指错目录（Chroma 会自动建空集合、"
            "count 读成 0，不报错）。请先用 scripts/verify_index.py 核对索引。")
    if sparse is None:
        sparse = BM25Index(backend.iter_corpus_records())
    hybrid = HybridRetriever(dense, sparse, HybridConfig.from_config(cfg))
    if gate_runner is None:
        gate_runner = _build_gate_runner(config)
    return _HybridPipelineRetriever(hybrid, config, sparse, gate_runner)


def _build_gate_runner(config: Mapping[str, Any]) -> Any | None:
    """装配 A7 质量门（Cross-Encoder 重排＋τ 门＋降级重试）。

    与标定脚本（eval/calibration/calibrate_rerank.py）使用同一 Scorer
    （CrossEncoderScorer）保证分数口径一致；``reranker.enable_gate=false``
    或无 reranker 段时返回 None（纯 A5 路径）。τ 必须用当前索引的标定值——
    换索引即作废旧标定（docs/rag-rerank-标定.md 的硬性纪律）。
    """
    section = (config or {}).get("reranker")
    if not isinstance(section, Mapping):
        return None
    from rag.rerank import CrossEncoderScorer, GateRunner, Reranker, RerankerConfig

    rc = RerankerConfig.from_config(config)
    if not rc.enable_gate:
        return None
    scorer = CrossEncoderScorer(rc)
    return GateRunner(Reranker(scorer, rc), config=rc)


def _build_retriever(config: Mapping[str, Any]) -> Any:
    """装配检索阶段（A5：BM25＋稠密 RRF 混合，输出 Hit 契约不变）。

    ``retrieval.hybrid_enabled=false`` 时退回纯稠密（pre-#91 路径逐字保留，
    final-v3 基线口径）——这是 R0 回退闸门的实现钩子（产品化路线图 D2）：
    线上诊断需要或口径回退时一键切换，默认 true 行为不变。
    """
    if not (config.get("retrieval") or {}).get("hybrid_enabled", True):
        from rag.retriever import build_retriever

        return build_retriever(config)
    return _build_hybrid(config, temporal=True)


def _build_matcher(config_path: Path) -> NegRuleMatcher:
    """从数据仓规则库装配确定性匹配器。"""
    store = load_store_from_config(config_path)
    return NegRuleMatcher(store)


def _safe_count(retriever: Any) -> int:
    """取检索后端的候选块数；不支持的实现返回 -1（不阻断装配）。"""
    backend = getattr(retriever, "backend", None)
    counter = getattr(backend, "count", None)
    if not callable(counter):
        return -1
    try:
        return int(counter())
    except Exception:  # noqa: BLE001 - 诊断用途，失败不阻断装配
        logger.warning("读取集合块数失败（诊断忽略）", exc_info=True)
        return -1


# ================================================================ 命令行


def _read_cases(path: Path) -> list[str]:
    """读项目描述文件：一行一条，``#`` 开头忽略。"""
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：真检索＋真规则＋Mock LLM 的端到端体检打印。"""
    parser = argparse.ArgumentParser(
        prog="python -m app.real_components",
        description="真实检索适配器端到端体检（真检索＋真规则；--qwen 换真 LLM）",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="本机配置文件")
    parser.add_argument(
        "--description", action="append", default=[],
        help="项目描述（可重复，用于多条样例）")
    parser.add_argument("--cases", default=None, help="项目描述文件：一行一条（# 注释）")
    parser.add_argument(
        "--qwen", action="store_true",
        help="用 qwen LLM 替换 Mock（需 .env 的 key）")
    parser.add_argument("--show-hits", action="store_true", help="打印检索/规则命中明细")
    parser.add_argument("--log-level", default="INFO", help="日志级别，缺省 INFO")
    args = parser.parse_args(argv)

    descriptions = list(args.description)
    if args.cases:
        descriptions.extend(_read_cases(Path(args.cases)))
    if not descriptions:
        parser.error("需要 --description 或 --cases 至少一个")

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(message)s",
    )

    config = _load_config(Path(args.config))
    llm = QwenLLM(config) if args.qwen else None
    pipeline = RealCheckupPipeline(args.config, llm=llm)
    logger.info("管线：%s（真检索＋真规则）", pipeline.name)

    for index, description in enumerate(descriptions, start=1):
        result = pipeline.run(description)
        logger.info("==== 案例 %d ====", index)
        if args.show_hits:
            plan = pipeline.components._plan(description)  # noqa: SLF001 - CLI 展示用
            logger.info("检索摘要：%s", plan.retrieval.summary())
            for hit in plan.hits:
                metadata = hit["metadata"]
                logger.info(
                    "  %s｜%s %s（%s，%s）",
                    hit["chunk_id"], metadata.get("doc_no") or "（无文号）",
                    metadata.get("clause_no") or "", metadata.get("validity") or "",
                    metadata.get("origin"))
            logger.info("②段规则命中：%d 条", len(plan.negative_hits))
        logger.info("%s", result.rendered_text)
        logger.info(
            "（耗时 %d ms · 生成尝试 %d 次 · 降级 %s）",
            result.elapsed_ms, result.attempts, result.degraded)
    return 0


if __name__ == "__main__":  # pragma: no cover - 入口
    raise SystemExit(main())
