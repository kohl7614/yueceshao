# Agri Compliance RAG · 县域涉农申报材料合规校验与修订智能助手

> **基于负面清单规则引擎 + RAG 的涉农资金申报“申报前体检”工具。只提示，不判定。**

[![CI](https://github.com/kohl7614/agri-compliance-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/kohl7614/agri-compliance-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![RAG](https://img.shields.io/badge/RAG-Rule%20Engine-1F4E79)](https://github.com/kohl7614/agri-compliance-rag)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[在线服务](https://yueceshao.cn/) · [GitHub Pages 演示](https://kohl7614.github.io/agri-compliance-rag/) · [项目状态](#项目状态) · [资产清单](docs/DATA_ASSETS.md) · [核心设计](#核心设计) · [架构](#架构) · [快速开始](#快速开始)

> **项目状态：在研，预计 2027 年 7 月结项。** 线上服务已部署在 [yueceshao.cn](https://yueceshao.cn/)（GitHub Pages 保留静态演示）；当前仓库包含规则引擎、检索、引用校验、评测、FastAPI 服务和静态演示；小程序与真实用户试点仍在迭代。政策原文、评测数据等数据资产保存在独立的私有数据仓 [kohl7614/agri-compliance-rag-data](https://github.com/kohl7614/agri-compliance-rag-data)（需授权访问）；向量索引与模型权重由部署环境单独维护，不进入代码仓库；具体版本、路径和 SHA-256 见 [数据与模型资产清单](docs/DATA_ASSETS.md)。
>
> **免责声明：** 本系统只输出申报前自查辅助参考，**不构成合规判定**；任何报告都不代表“项目可以申报”。请以政策法规原文及主管部门意见为准。系统不输出“该项目合规 / 可以申报”类结论。

![四段式体检报告演示](docs/assets/r6-dual-mode/online-done-report.png)

## 解决什么问题

粤东西北县域强村公司、合作社在申请涉农专项资金时，常见四类问题：

1. 政策分散在国家、省、市、县四级，找不到、对不上；
2. 政策存在版本更替，引用废止条款会导致材料反复退回；
3. 申报材料缺项漏项，需要多轮补正；
4. 容易误触涉农资金负面清单，带来申报风险。

Agri Compliance RAG 把这件事界定为 **“申报前政策适配与负面清单风险提示”**，输出一份四段式体检报告：

| 段落 | 输出内容 |
|---|---|
| ① 适用政策清单 | 与项目描述匹配的现行政策条款，以及条款时效状态、置信标签 |
| ② 负面清单命中提示 | 命中的禁止性条款，附依据文号、条款号、生效日期与命中类型 |
| ③ 材料缺项清单 | 按适用政策列出的应备材料 |
| ④ 修改建议 | 面向申报表述的建议，不做合规定性 |

产品姿态是**只提示、不判定**：页面与报告固定展示免责声明。

## 核心设计

### 1. 负面清单不靠检索，靠确定性扫描

禁止性条款的漏报代价远高于误报。系统把各级资金管理办法中的禁止条款归并为结构化规则，对项目描述做全量扫描；规则命中后再由大模型做一次**蕴含复核**，两路取并集。第②段不依赖向量召回。

### 2. LLM 不直接写文号

生成层只输出 `[Cn]` 形式的引用标记；文号、条款号、发布日期由检索块的元数据查表注入，再由确定性校验器检查：

- 标记是否存在；
- 上下文是否支持引用；
- 是否出现“合规 / 可以申报”等姿态禁语；
- 免责声明是否在位。

校验失败会重试，仍失败则显式降级标注，不把未经核验的引用混进报告。

### 3. RAG 只负责“适用政策”

检索走混合召回：BM25 + 稠密向量 → RRF 融合 → Cross-Encoder 重排 → 时效过滤与质量门。检索结果不足时宁可返回“未覆盖”，不强行生成。政策版本关系用文档级元数据与注册表管理，不建 Graph-RAG。

### 4. 引用和规则都可以复算

项目构造了由审计公告改编的条款级评测题集，包含规则扫描、检索、重排、蕴含复核、引用生成等可切换模块；评测脚本保留逐案例运行记录与可复算产物。

## 当前评测基线

以下为团队在内部审计公告题集上的阶段性结果（2026-11 复测），不是对外承诺：

- 语料索引：**20,099 个条款块 / 718 篇政策文件**；
- 负面清单：**2,045 条**结构化规则；
- 评测集：**142 例**带条款级标注的申报风险案例；
- 评测指标：匹配率 **97.78%**，召回率 **95.65%**，引用错误率 **0.00%**。

这些数字会随语料、切块、模型与规则库版本变化；详细实验口径和已知边界见 `docs/` 下的评测文档。

## 架构

```text
项目描述
   │
   ├─（RAG 分支）BM25 + 稠密检索 → RRF → Cross-Encoder 重排 → 时效过滤 / 质量门
   │
   └─（规则分支）负面清单全量确定性扫描
                    │
                    └─ LLM 蕴含复核（与规则命中取并集）
                              │
                              ▼
   四段式结构化生成（[Cn] 标记式引用）
                              │
                              ▼
   确定性校验：标记 / 上下文 / 姿态禁语 / 免责声明 / AI 标识
                              │
                              ▼
                      四段式体检报告
```

技术栈：Python · FastAPI · LangGraph · Chroma · SQLite（文号注册表）· BM25 · 本地 embedding / reranker · 静态 HTML / CSS / JS 前端。

## 项目状态

| 模块 | 状态 | 说明 |
|---|---|---|
| 规则引擎 | 已落地 | 负面清单结构化规则 + 确定性匹配 + LLM 蕴含复核 |
| 检索管线 | 已落地 | BM25 / 稠密检索、RRF、Cross-Encoder 重排、时效过滤、质量门 |
| 生成与引用 | 已落地 | 四段式 schema、标记式引用、确定性校验、免责声明注入 |
| 评测 | 已落地 | 142 例审计题集、消融开关、逐案例运行记录 |
| FastAPI 服务 | 已部署，持续迭代 | 线上入口 yueceshao.cn；`/api/checkup` 异步任务、`/api/tasks/{id}` 轮询、健康检查 |
| 小程序 / 真实试点 | 规划 / 开发中 | 计划在结项前继续推进 |

本项目是广东财经大学大数据与人工智能学院 **2026–2027 学年“双百工程”科技发明制作 B 类** 项目，并已作为学校“挑战杯”参赛项目推进；预计 **2027 年 7 月** 结项。

## 快速开始

### 在线体验

打开 [yueceshao.cn](https://yueceshao.cn/)；后端健康状态可从 `GET /health` 查看。

### 离线静态演示（零依赖）

直接打开 `docs/index.html`，或启动一个本地静态服务器：

```bash
git clone https://github.com/kohl7614/agri-compliance-rag.git
cd agri-compliance-rag
python3 -m http.server 8080 -d docs
# 浏览器打开 http://localhost:8080
```

GitHub Pages 演示保留在 [kohl7614.github.io/agri-compliance-rag](https://kohl7614.github.io/agri-compliance-rag/)，可作为静态备用入口。

### 运行测试

```bash
pip install -r requirements.txt
pytest -q
```

CI 运行 pytest；部分真实数据与在线推理相关用例需要额外配置。

### 启动 API 服务

API 需要本地或部署环境中的政策索引、embedding / reranker 模型和 LLM API key；政策与评测数据由私有数据仓 [kohl7614/agri-compliance-rag-data](https://github.com/kohl7614/agri-compliance-rag-data) 管理，密钥不进入仓库。部署步骤见 [`docs/部署指南-20261121.md`](docs/部署指南-20261121.md)。核心入口为：

```bash
# 配置与数据落位后
uvicorn app.real_main:create_real_app --factory --host 127.0.0.1 --port 8000
```

## 目录结构

```text
agri-compliance-rag/
├── rag/              # 检索管线：loader → chunker → indexer → retriever → hybrid → rerank
├── rules/            # 负面清单规则库与确定性匹配引擎
├── gen/              # 提示词 / 四段式 schema / 标记式引用 / 确定性校验
├── eval/             # 评测、消融开关、标定与复算产物
├── app/              # FastAPI 服务与 LangGraph 编排
├── scripts/          # 索引核验、评测辅助脚本
├── tests/            # pytest 测试
├── docs/             # 静态演示与设计/部署文档
├── LICENSE           # MIT 许可证
├── README.md         # 对外展示（本文件）
├── docs/DEVELOPMENT.md  # 内部开发规范与协作流程
├── config.example.json
└── requirements.txt
```

政策语料、评测数据等数据资产由私有数据仓 [kohl7614/agri-compliance-rag-data](https://github.com/kohl7614/agri-compliance-rag-data) 管理；向量索引与模型权重按部署环境配置，API key 不进入任何仓库。本代码仓库只保留代码、示例配置和必要的短摘录。资产版本、校验值与部署位置见 [数据与模型资产清单](docs/DATA_ASSETS.md)。

## 团队与许可

**项目团队**：广东财经大学 · 大数据与人工智能学院 · “双百工程”科技发明制作 B 类项目组

团队成员（点击头像进入 GitHub 主页）：

<table>
<tr>
<td align="center"><a href="https://github.com/kohl7614"><img src="https://github.com/kohl7614.png?size=120" width="80" height="80" alt="kohl7614"></a><br><a href="https://github.com/kohl7614"><b>kohl7614</b></a><br><sub>项目负责人</sub></td>
<td align="center"><a href="https://github.com/Xzj0202"><img src="https://github.com/Xzj0202.png?size=120" width="80" height="80" alt="Xzj0202"></a><br><a href="https://github.com/Xzj0202"><b>Xzj0202</b></a><br><sub>团队成员</sub></td>
<td align="center"><a href="https://github.com/kelier1"><img src="https://github.com/kelier1.png?size=120" width="80" height="80" alt="kelier1"></a><br><a href="https://github.com/kelier1"><b>kelier1</b></a><br><sub>团队成员</sub></td>
<td align="center"><a href="https://github.com/magic-42"><img src="https://github.com/magic-42.png?size=120" width="80" height="80" alt="magic-42"></a><br><a href="https://github.com/magic-42"><b>magic-42</b></a><br><sub>团队成员</sub></td>
</tr>
</table>

代码部分采用 [MIT License](LICENSE)。政策语料、评测数据、向量索引和模型权重按前述数据仓与部署环境管理，不随代码仓库分发。内部开发规范、Git 流程与 AI 协作约定见 [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md)。
