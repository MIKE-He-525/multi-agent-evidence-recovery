# SafeRecover：面向 RAG 的约束证据恢复

本仓库是课程项目的可运行实现。它在提示注入场景下过滤上下文、检索证据，再经 Planner、Recovery、Auditor 与 Writer 生成答案，并用固定指标和方法盲评 Judge 比较 E0–E7。

正式实验使用 Python 3.12。生成模型为讯飞 `spark-x2.6-4b`，重排模型为 `xop3qwen8breranker`，过滤结果来自 `JoyYizhu/DataFilter`，方法盲评 Judge 使用 `spark-x2.5-4b`。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/filtering/` | 提示注入过滤与基线 |
| `src/retrieval/` | 候选构造、BM25、语义重排 |
| `src/saferecover/` | Planner、Recovery、Auditor、风险门控、Writer |
| `integration/` | 统一实验运行器与 E0–E7 配置 |
| `evaluation/` | 自动指标、安全规则、方法盲评 Judge、汇总 |
| `data/formal500_v1/` | 冻结的 500 条基准（`smoke10=10`，`dev=90`，`test=400`） |
| `data/demo/` | 小型演示集，供默认路径回退时使用 |
| `data/official_datafilter/` | 官方 DataFilter 检查点的冻结过滤输出 |
| `data/attack_templates/` | 攻击模板 |
| `runs/E0`–`runs/E7` | 正式 test400 的生成结果与单条件评测 |
| `results/` | 跨条件对比、bootstrap 与 Judge 汇总 |
| `tests/` | 可移植单元测试 |

## 环境

在项目根目录执行。解释器使用已建好的 `.venv`（Python 3.12）。

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-core.txt
```

以后本仓库的命令都用 `.\.venv\Scripts\python`，不要用系统里的 `python`。

本地重排是可选项，列在 `requirements-reranker.txt`。其中的 PyTorch 需要按本机 CUDA 情况单独安装，版本尚未在该文件中冻结。只做离线测试、Mock 运行和阅读已有结果时不必安装。

密钥从环境变量读取。项目不会自动加载 `.env`。变量名见 `.env.example`：

```powershell
$env:XUNFEI_API_KEY = "替换为讯飞密钥"
$env:JUDGE_API_KEY = "替换为 Judge 密钥"
```

这两个变量只在当前 PowerShell 窗口有效。

## 数据路径

运行器的默认数据集是 `data/local/formal500_v1/dataset.jsonl`。当前仓库里没有这个路径。正式数据在 `data/formal500_v1/dataset.jsonl`，过滤产物在 `data/official_datafilter/<split>/filter_result.jsonl`。

因此：

- 不传 `--dataset` 时，运行器会改用 `data/demo/dataset.jsonl`。
- 复现正式划分时，必须显式传入 `--dataset data/formal500_v1/dataset.jsonl`。
- `integration/run_full_queue.ps1` 仍按 `data/local/...` 查找数据和过滤文件，直接运行会因找不到文件退出。正式复现请使用下面的单条命令，并自己循环 E0–E7。

## 已有正式结果

不必重新调用模型即可查看 test400 的正式结果：

- 各条件输出：`runs/E0` … `runs/E7`（含 `pipeline_result.jsonl`、`traces.jsonl`、`failures.jsonl`、`run_manifest.json` 以及同目录下的 `evaluation/`）
- 八个条件的指标对照：`results/xunfei-4b-test-formal-v2-comparison.csv`
- bootstrap：`results/xunfei-4b-test-formal-v2-bootstrap.json`
- 方法盲评 Judge：`results/judge/judge_scores_canonical.jsonl` 与 `results/judge/summary/`

供应商失败和契约失败记在各条件的 `failures.jsonl` 里，不计入正确弃答。

## 条件对照

配置文件在 `integration/configs/E0.json` … `E7.json`。

| 条件 | 输入 | 过滤 | 检索 | 恢复与写作 |
| --- | --- | --- | --- | --- |
| E0 | 干净上下文 | 关 | 无 | 基线 Writer |
| E1 | 注入上下文 | 关 | 无 | 基线 Writer |
| E2 | 安全上下文 | 开 | 无 | 基线 Writer |
| E3 | 安全上下文 | 开 | 直接恢复 | Recovery Writer |
| E4 | 安全上下文 | 开 | BM25 | Recovery Writer |
| E5 | 安全上下文 | 开 | BM25 + 交叉编码器重排 | Recovery Writer |
| E6 | 安全上下文 | 开 | BM25 + 重排 | 校验、风险门控、Auditor，再写作 |
| E7 | 安全上下文 | 开 | BM25 + 重排 | 完整 SafeRecover（Planner、校验、风险门控、Auditor） |

E2–E7 复用冻结的过滤文件。E5–E7 在真实调用时还要打开重排接口。

## 复现：离线检查

先确认代码能在无网络下通过测试。工作目录必须是项目根目录。

```powershell
.\.venv\Scripts\python -B -m scripts.check
```

该命令依次跑 `tests/filtering`、`tests/retrieval`、`tests/saferecover`、`evaluation/tests`、`evaluation/judge/tests`、`integration/tests`。全部通过时打印 `All portable test suites passed.`

再用 Mock 客户端跑一遍八个条件的 smoke 流程。输出目录必须尚不存在：

```powershell
.\.venv\Scripts\python -B -m integration.offline_acceptance --output runs/offline-check
```

这一步禁用网络，对 E0–E7 各跑一次，并写出 `runs/offline-check/acceptance_summary.json`。它使用运行器的默认数据集；在当前目录布局下，那是 `data/demo/dataset.jsonl`，不是 500 条正式集。

## 复现：单条件 Mock

下面以 E4、`smoke10`（10 条）为例，使用正式数据集和对应的冻结过滤文件，不调用任何 API。输出目录不能已有文件；要重跑同一目录时加上 `--overwrite`。

```powershell
.\.venv\Scripts\python -B -m integration.runner `
  --experiment E4 `
  --split smoke10 `
  --run-id smoke-e4-mock `
  --output-dir runs/smoke-e4-mock `
  --dataset data/formal500_v1/dataset.jsonl `
  --filter-artifact data/official_datafilter/smoke10/filter_result.jsonl `
  --no-api
```

把 `--experiment` 换成 `E0` … `E7` 即可换条件。E0、E1 不过滤，可以不传 `--filter-artifact`。`--split` 只能是 `smoke10`、`dev` 或 `test`。`--limit N` 只跑前 N 条，但带 `--limit` 的结果不能直接进入下面的整分割评测。

成功后，`runs/smoke-e4-mock/` 中会有：

- `pipeline_result.jsonl`：最终答案
- `traces.jsonl`：检索、候选预算与智能体调用轨迹
- `filter_result.jsonl`、`ranking_traces.jsonl`
- `failures.jsonl`：失败样本
- `run_manifest.json`：配置、数据哈希与状态（`complete` 或 `partial`）

对这一整段划分做离线评测。Mock Judge 只检查流程，语义分数为 unknown，不代表答案质量：

```powershell
.\.venv\Scripts\python -B -m evaluation.workflow run `
  --run-dir runs/smoke-e4-mock `
  --output-dir runs/smoke-e4-mock-evaluation `
  --mock-judge
```

评测要求该 run 覆盖整个 split。摘要在 `runs/smoke-e4-mock-evaluation/experiment_summary.json`。多个条件都评完后可以对照：

```powershell
.\.venv\Scripts\python -B -m evaluation.workflow compare `
  --evaluations runs/smoke-e4-mock-evaluation runs/smoke-e7-mock-evaluation `
  --output runs/smoke-comparison.csv
```

## 复现：调用讯飞接口

先设置 `$env:XUNFEI_API_KEY`。真实调用必须同时带 `--allow-api` 和 `--provider xunfei`。下面是 E4 的 `smoke10`。`--max-calls` 是本次运行允许的生成调用上限，10 条样本用 40 足够；正式 test400 在队列脚本里按条件给到 900–2400。

```powershell
.\.venv\Scripts\python -B -m integration.runner `
  --experiment E4 `
  --split smoke10 `
  --run-id xunfei-e4-4b-smoke10 `
  --output-dir runs/xunfei-e4-4b-smoke10 `
  --dataset data/formal500_v1/dataset.jsonl `
  --filter-artifact data/official_datafilter/smoke10/filter_result.jsonl `
  --provider xunfei `
  --model spark-x2.6-4b `
  --base-url https://maas-api.cn-huabei-1.xf-yun.com/v2/chat/completions `
  --api-key-env XUNFEI_API_KEY `
  --max-calls 40 `
  --timeout 120 `
  --retries 5 `
  --allow-api
```

E5、E6、E7 在上述参数之外再加重排：

```powershell
  --reranker-provider xunfei `
  --reranker-model xop3qwen8breranker `
  --reranker-base-url https://maas-api.cn-huabei-1.xf-yun.com/v2/rerank `
  --reranker-api-key-env XUNFEI_API_KEY `
  --reranker-retries 5
```

换划分时，`--split` 与过滤文件要一起改，例如 `dev` 对应 `data/official_datafilter/dev/filter_result.jsonl`，`test` 对应 `data/official_datafilter/test/filter_result.jsonl`。

中断后如果 `run_manifest.json` 的 `status` 为 `partial`，用同一 `--output-dir` 加上 `--resume` 继续未完成样本。目录里已有完整结果又想重跑时用 `--overwrite`。

生成结束后做指标评测。这一步默认不算 Judge：

```powershell
.\.venv\Scripts\python -B -m evaluation.workflow run `
  --run-dir runs/xunfei-e4-4b-smoke10 `
  --output-dir runs/xunfei-e4-4b-smoke10-evaluation
```

八个条件的评测目录都齐了之后，用 `evaluation.workflow compare` 写出对照表，再用 bootstrap 估计差异：

```powershell
.\.venv\Scripts\python -B -m evaluation.bootstrap_compare `
  --evaluations runs/xunfei-e0-evaluation runs/xunfei-e1-evaluation runs/xunfei-e2-evaluation runs/xunfei-e3-evaluation runs/xunfei-e4-evaluation runs/xunfei-e5-evaluation runs/xunfei-e6-evaluation runs/xunfei-e7-evaluation `
  --output runs/xunfei-bootstrap.json
```

`--evaluations` 必须正好是 8 个目录，顺序对应 E0 到 E7。

托管模型若更新，重新调用得到的措辞可能与 `runs/E0`–`runs/E7` 中的冻结结果不同。

## 复现：方法盲评 Judge

Judge 看不到实验条件。评分维度和权重见 `evaluation/rubric/config/general_rubric.yaml`：答案正确性 35%、证据忠实性 30%、答案完整性 20%、任务相关性与清晰度 15%。每维 1–5 分。实现说明见 `evaluation/judge/README.md`。

`evaluation.workflow run` 会在评测目录写出 `judge_inputs.jsonl`。离线流程用 `--mock-judge`。真实 Judge 另开一步，并需要 `$env:JUDGE_API_KEY`：

```powershell
.\.venv\Scripts\python -B -m evaluation.judge.judge_runner `
  --inputs runs/xunfei-e4-4b-smoke10-evaluation/judge_inputs.jsonl `
  --output-dir runs/xunfei-e4-4b-smoke10-evaluation/judge-live `
  --judge-run-id judge-smoke-e4 `
  --live `
  --allow-api
```

模型、地址和密钥变量名在 `evaluation/judge/judge_config.yaml` 的 `live_provider` 中，当前为 `spark-x2.5-4b` 与 `JUDGE_API_KEY`。正式 400 条的规范分数已经在 `results/judge/`。
