# 数据、索引与模型资产

> 本文和 [`assets-manifest.json`](assets-manifest.json) 是资产版本、位置和校验值的清单。大型二进制不进入代码仓库，也不塞进 `yueceshao-data` 的普通 Git 历史。

## 一句话分工

| 资产 | 放在哪里 | 是否进 Git |
|---|---|---|
| 政策原文、清洗文本、registry、条款归并、审计公告评测数据 | 私有数据仓 `kohl7614/yueceshao-data` | 是，但只在该私有仓 |
| 向量索引 `.chroma` | 开发机构建目录 + 服务器部署目录 | 否 |
| Embedding 模型 `Qwen3-Embedding-0.6B` | 开发机缓存 + 服务器部署目录 | 否 |
| Reranker 模型 `bge-reranker-v2-m3` | 开发机缓存 + 服务器部署目录 | 否 |
| API key 等密钥 | 服务器环境变量 / root 0600 文件 | 否，任何仓库都不放 |

当前索引：**20,099 条向量，1024 维，718 篇入库文档**；线上 `/health` 于 2026-12-18 返回 `index_chunks: 20099`，与本地索引一致。

## 数据仓

- 仓库：[kohl7614/yueceshao-data](https://github.com/kohl7614/yueceshao-data)（**私有，需授权**）
- 当前核对到的 `main`：`cf585759e2f965c471faa091c741e5862f2fd39d`
- 索引构建记录使用的数据快照：`9b05544af86d3d94bfe7fe0f0cd39ff2a2add6c4`（见 [`rag-index-rebuild-20261107.md`](rag-index-rebuild-20261107.md)）
- 后续数据仓提交包含标注/清单修订，但未自动触发索引重建；**改动政策原文、切块输入或条款归并数据后，应按下面流程重建并重新核对块数**。

## 向量索引

| 项 | 值 |
|---|---|
| Collection | `yueceshao_clauses` |
| 维度 | 1024 |
| 向量数 | 20,099 |
| 入库文档数 | 718 |
| 构建记录 | 2026-11-08；数据 `9b05544`；`rag/` 代码 `f7f70320` |
| 本地构建目录 | `yueceshao-dev/.chroma/`（约 200MB） |
| 服务器目录 | `/opt/yueceshao/yueceshao/.chroma/` |
| 逐文件 SHA-256 | 见 [`assets-manifest.json`](assets-manifest.json) 的 `index.files` |

不要使用旧副本：`yueceshao-real-adapter/.chroma` 仍是 18,262 条旧索引；`yueceshao-review-agent/.chroma` 同样不是当前正本。

重建/验收步骤见 [`rag-index-rebuild-20261107.md`](rag-index-rebuild-20261107.md)：

```bash
python -m scripts.verify_index --config config.json --expected-count 20099 --sample 10
```

## 模型权重

| 角色 | 模型 | 来源 | 服务器路径 | 权重文件 SHA-256 |
|---|---|---|---|---|
| Embedding | `Qwen/Qwen3-Embedding-0.6B` | ModelScope | `/opt/yueceshao/models/Qwen3-Embedding-0.6B` | `0437e45c…23fd` |
| Reranker | `BAAI/bge-reranker-v2-m3` | Hugging Face | `/opt/yueceshao/yueceshao/models/bge-reranker-v2-m3` | `d9e3e081…5286` |

模型权重从上游模型仓获取，部署时按 `model.safetensors` 的 SHA-256 核对；完整值、字节数和本地观察路径见 [`assets-manifest.json`](assets-manifest.json)。模型权重约 3.2GB，**不要提交到 GitHub 普通仓库**：会把仓库体积和 clone 成本推到不可接受的程度，而且模型本身有可复现的上游来源。

### 服务器核对（2026-12-18）

已通过只读 SSH 核对：

- 服务器上 embedding / reranker 的 `model.safetensors` SHA-256 与本地一致；
- 服务器上索引的 5 个 segment 文件 SHA-256 与本地构建快照一致；
- 服务器上的 `chroma.sqlite3` SHA-256 与本地快照不同：它是运行中的可变数据库，线上查询/写入会改变其内容，不应当拿它当不可变产物校验值。可校验的是 segment 文件、模型权重和 `/health` 的 `index_chunks`。

## 为什么不让数据仓“全包”

`yueceshao-data` 的职责是**可审计的语料与评测数据**；向量索引是由“数据版本 + 切块器 + embedding 模型”共同生成的**派生产物**，模型权重则是外部依赖。把它们一起放进 Git 会混合三类不同生命周期的东西，也会让数据仓失去“小、可审阅、可 clone”的性质。当前做法是把它们分开，并用清单把三者钉在同一组版本上。

如果后续确实需要把索引作为固定交付物分发，优先放到对象存储或 Release 附件，并同步更新 `assets-manifest.json`；不要直接 `git add .chroma/ models/`。

## 校验与变更约定

- 本地核对模型权重：

  ```bash
  shasum -a 256 /path/to/Qwen3-Embedding-0.6B/model.safetensors
  shasum -a 256 /path/to/bge-reranker-v2-m3/model.safetensors
  ```

  分别与 manifest 的 `weight_sha256` 比较。

- 线上状态核对：

  ```bash
  curl -s https://yueceshao.cn/health
  ```

- 更新索引后，必须同步更新：
  - 构建日期；
  - 使用的数据仓 commit 与代码 commit；
  - 向量数、文档数；
  - `index.files` 的 SHA-256；
  - 线上 `/health` 的核对结果。

- API key 不属于资产清单；只通过服务器环境变量/系统配置注入。
