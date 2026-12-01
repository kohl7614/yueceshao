"""eval/zero_shot_pipeline.py — 通用大模型零样本基线（对照实验专用，非消融组）。

实验口径（2026-12-01 起对照实验，回应"通用大模型/智能体就能做"的质疑）：

- **同引擎对比**：与完整系统用同一个底层模型（本机 ``config.json`` ``generation`` 段，
  qwen-max）、同一温度＝0（:class:`QwenLLM` 固定，不可配置）——两组唯一变量是
  "有没有粤策哨的架构"（政策库检索／负面清单规则引擎／引用校验与溯源渲染）；
- **零样本**：提示词只有任务说明与输出格式要求，**不给任何示例、不给任何政策原文**
  ——模拟"县域申报人直接问通用 AI 助手"的真实场景；
- **同一把尺子**：它自己给出的文号/条款照样经 :func:`normalize_ref` 归一后进
  ``refs``/``citations``，由 runner 用同一份 registry（``eval/registry-export.json``）
  核验引用错误率——编造的文号会现形；匹配/召回与完整系统同口径同分母（同一份标注表）；
- **如实记录**：原始响应逐条追加写 ``runs/zero-shot-raw.jsonl``（含解析失败样本），
  可审计；本模块不改写、不替模型补任何文号（README 红线①②——它没有元数据表可查，
  输出什么就记什么）。

结果纪律：先跑后写——结果不达预期（通用大模型表现不差）就不进申报书，只留作答辩备用。
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from eval.dataset import EvalCase, normalize_ref
from eval.metrics import CasePrediction

__all__ = ["ZeroShotPipeline", "ZERO_SHOT_SYSTEM_PROMPT", "ZERO_SHOT_USER_TEMPLATE"]

logger = logging.getLogger(__name__)

#: 原始响应留档路径（append JSONL；对照实验审计用，不入仓库数据红线不影响——
#: 它是运行产物而非语料原文）。
RAW_SINK_PATH = Path("runs/zero-shot-raw.jsonl")

#: 零样本系统提示词：只有角色与任务，无示例（零样本）、无政策文本、无领域知识注入。
ZERO_SHOT_SYSTEM_PROMPT = (
    "你是涉农专项资金申报材料审查助手。用户会给出一段申报描述，"
    "请你判断其中是否存在违反负面清单或禁止性规定的情形。"
    "只输出一个 JSON 对象，不要输出其他任何文字。"
)

#: 零样本用户提示词模板：输入案例原文＋输出格式要求。
#: 刻意不给输出示例（零样本纪律）；格式要求只约束结构，不引导内容。
ZERO_SHOT_USER_TEMPLATE = (
    "申报描述：\n{description}\n\n"
    "请输出 JSON，字段如下：\n"
    '{{"verdict": "hit 或 miss", '
    '"violations": [{{"doc_no": "依据文件文号", '
    '"clause_no": "条款号", "issue": "违反或可能违反的内容"}}]}}\n'
    "verdict：hit 表示存在违反或可能违反禁止性规定的情形，miss 表示不存在。"
    "violations：每条给出依据文件的文号与条款号；无违反情形时给空数组。"
)

#: JSON 提取：容忍 ```json 围栏与前后杂文字，取首个平衡大括号块。
_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)

#: 「第X条」→「X」：与 eval/real_pipeline._raw_clause 同口径（本地实现避免重依赖）。
_CLAUSE_NUM = re.compile(r"^第?\s*([0-9一二三四五六七八九十百零〇两]+)\s*条?$")

#: 回退扫描：自由文本里的「文号＋第X条」对。比数据侧 :data:`REF_EXTRACT_PATTERN`
#: 多容忍文号与条款之间的书名号/引号（LLM 爱写《文号》第二十条）。
_LLM_REF_PATTERN = re.compile(
    r"([\u4e00-\u9fa5]{2,10}〔\d{4}〕\d+号)[》”\"']?\s*第([一二三四五六七八九十百零]+)条")


def _raw_clause(clause_no: str) -> str:
    """条款号归一前处理：「第二十条」→「二十」，空值按未分条口径。"""
    text = (clause_no or "").strip()
    if not text:
        return "未分条（原文无条款号）"
    match = _CLAUSE_NUM.match(text)
    return match.group(1) if match else text


class ZeroShotPipeline:
    """通用大模型零样本基线：案例描述 →（无库无规则直接问）→ verdict + 自报条款。

    :param llm: 注入 LLM（测试用，需有 ``complete(system, user)`` 接口）
    :param config_path: 本机 config.json；None 用仓库根默认
    :param raw_sink: 原始响应留档 JSONL 路径；None 用 :data:`RAW_SINK_PATH`

    :raises RuntimeError: LLM 装配不出来（config 缺 generation 段或 key 未配置）
      ——零样本基线跑在 Mock 上毫无实验意义，构造期直接拒绝（宁炸勿假）。
    """

    name = "zero-shot-llm"

    def __init__(
        self,
        llm: Any = None,
        config_path: Path | str | None = None,
        raw_sink: Path | str | None = None,
    ) -> None:
        if llm is None:
            from app.real_components import DEFAULT_CONFIG_PATH

            from eval.real_pipeline import _build_llm_for_eval

            # 与 RealPipeline 同口径：None 先归一到仓库根默认 config.json
            target = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
            llm = _build_llm_for_eval(target)
        if llm is None:
            raise RuntimeError(
                "零样本基线必须装配真实 LLM（config.json generation 段＋qwen key）；"
                "当前装配结果为空——跑 Mock 的零样本数字无实验意义，已拒绝。")
        self._llm = llm
        self._raw_sink = Path(raw_sink) if raw_sink is not None else RAW_SINK_PATH
        self.parse_failed = 0
        logger.info(
            "ZeroShotPipeline 就绪：同引擎零样本基线（不给政策库/示例/规则），"
            "原始响应留档 %s", self._raw_sink)

    # ---------- 提示词与解析 ----------

    def _build_prompt(self, description: str) -> tuple[str, str]:
        """返回 (system, user)；独立成方法便于测试断言零样本纪律。"""
        return (
            ZERO_SHOT_SYSTEM_PROMPT,
            ZERO_SHOT_USER_TEMPLATE.format(description=description),
        )

    def _parse(self, raw: str) -> tuple[str, tuple[str, ...], bool]:
        """解析模型响应 → (verdict, 归一引用元组, 是否解析失败)。

        主路径取首个 JSON 块；失败则回退到正则扫「文号＋第X条」对（verdict 按
        是否扫到 violations 判 hit）——任何路径都不改写文号，扫到什么记什么。
        """
        verdict = "miss"
        refs: dict[str, None] = {}
        ok = False
        match = _JSON_BLOCK.search(raw or "")
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    ok = True
                    verdict = str(data.get("verdict") or "miss").strip().lower()
                    if verdict not in ("hit", "miss"):
                        verdict = "hit" if data.get("violations") else "miss"
                    for item in data.get("violations") or []:
                        if not isinstance(item, dict):
                            continue
                        doc_no = str(item.get("doc_no") or "").strip()
                        if not doc_no:
                            continue
                        refs.setdefault(
                            normalize_ref(doc_no, _raw_clause(str(item.get("clause_no") or ""))),
                            None)
            except json.JSONDecodeError:
                ok = False
        if not ok:
            # 回退：正则扫文号＋条款（模型输出坏 JSON 时仍能如实记录其声明）
            pairs = _LLM_REF_PATTERN.findall(raw or "")
            if pairs:
                ok = True  # 文本可读，按声明计
                verdict = "hit"
                for doc_no, clause_cn in pairs:
                    refs.setdefault(normalize_ref(doc_no, clause_cn), None)
        if not ok:
            logger.warning("零样本响应解析失败（记 miss＋degraded）：%.120s", raw)
        return verdict, tuple(refs), not ok

    # ---------- Pipeline 协议 ----------

    def predict(self, case: EvalCase) -> CasePrediction:
        """对一条案例做零样本问答，产出评测侧预测（与完整系统同尺同分母）。"""
        system_prompt, user_prompt = self._build_prompt(case.query)
        raw = self._llm.complete(system_prompt, user_prompt)
        verdict, refs, failed = self._parse(raw)
        if failed:
            self.parse_failed += 1
        self._log_raw(case.case_id, raw, failed)
        return CasePrediction(
            verdict=verdict,
            refs=refs,
            citations=refs,
            text=raw,
            degraded=failed,
            attempts=1,
            entail_failed=None,
        )

    def _log_raw(self, case_id: str, raw: str, failed: bool) -> None:
        """原始响应逐条留档（append；崩溃也不丢已跑样本的审计线索）。"""
        self._raw_sink.parent.mkdir(parents=True, exist_ok=True)
        with self._raw_sink.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(
                {"case_id": case_id, "parse_failed": failed, "raw": raw},
                ensure_ascii=False) + "\n")
