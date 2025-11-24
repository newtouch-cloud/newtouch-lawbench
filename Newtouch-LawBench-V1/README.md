# Newtouch-LawBench-V1：法律大模型评测基准

Newtouch-LawBench-V1 是一个面向中文法律场景的大语言模型评测基准，用于系统性衡量模型在法律知识、法律理解与法律应用等方面的综合能力。  
本基准提供标准化的数据集与评测流程，帮助研究者与开发者客观比较不同模型在法律任务上的表现。

---

## 基准整体表现

![Newtouch-LawBench-V1 评测结果示意图](./assets/results.png)

下表展示了多个主流大模型在 Newtouch-LawBench-V1 上的表现（分数范围为 0–100）：

| 任务类别         | 子任务               | Newtouch-Law | Qwen3-Max | Qwen3-Next-80B-A3B-Instruct | Qwen2.5-72b-Instruct | Qwen2.5-32b-Instruct | ShengbinYue-LawLLM-7B | DeepSeek-V3.2-Exp |
|------------------|----------------------|--------------|-----------|-----------------------------|-------------|-------------|-----------|------------------|
| 法律知识记忆     | M-1 法律概念识别     | 86           | 80.62     | 79.60                       | 78.81       | 77.89       | 77.35     | 75.01            |
|                  | M-2 法律规则记忆     | 76           | 67.35     | 64.67                       | 60.02       | 58.19       | 48.42     | 65.41            |
|                  | M-3 法律时效知识     | 91           | 92.33     | 80.00                       | 84.67       | 82.33       | 52.67     | 86.00            |
| 法律知识理解     | U-1 法律体系化理解   | 81           | 77.73     | 71.82                       | 74.94       | 66.3       | 5.19      | 69.86            |
|                  | U-2 法律事实核验     | 79           | 69.28     | 69.04                       | 63.78       | 62.91       | 61.45     | 66.46            |
|                  | U-3 法律要素识别     | 92           | 90.90     | 88.52                       | 90.97       | 90.98       | 91.26     | 90.00            |
|                  | U-4 争议焦点识别     | 71           | 60.50     | 56.70                       | 57.20       | 51.70       | 47.40     | 47.80            |
| 法律知识应用     | A-1 多跳推理         | 87           | 81.89     | 78.62                       | 74.79       | 71.00       | 37.76     | 75.98            |
|                  | A-2 法律文书生成     | 71           | 51.35     | 49.76                       | 47.10       | 45.56       | 40.27     | 50.33            |
|                  | A-3 法律咨询生成     | 73           | 62.85     | 57.71                       | 56.07       | 51.17       | 59.58     | 59.35            |
| **总分**         | —                    | **80.70**    | **73.48** | **69.64**                   | **68.84**   | **65.80**   | **52.14** | **68.62**        |

> 注：以上结果仅为示例/当前版本的评测结果，具体数值可能随基准、模型版本或评测配置的更新而调整。

---

## 目录结构

项目根目录结构如下：

```bash
.
├── data/              # 评测数据集，包含多个任务的 .jsonl 文件
├── scripts/           # 评测与计分脚本（本地评测 / ModelScope API / 各任务评分）
├── output/            # 保存模型预测结果与最终评测报告
└── readme.txt         # 原始命令示例与补充说明
```

- `data/`：存放各子任务的原始评测数据（`.jsonl` 格式）。
- `scripts/`：包含模型推理脚本（本地 / 远程）及各任务的计分脚本。
- `output/`：默认输出目录，用于保存模型预测与评估结果。
- `readme.txt`：原始命令说明，部分任务的详细用法可参考此文件。

---

## 数据集说明

![Newtouch-LawBench-V1 数据集说明示意图](./assets/overall.png)

Newtouch-LawBench-V1 当前包含 3 大类、共 10 个子任务，均以 `.jsonl` 文件形式存放于 `data/` 目录下。各任务的设计目标、数据来源与评测度量如下表所示：

| 认知层次       | ID  | 任务名称         | 数据来源                                       | 度量标准        | 类型        |
|----------------|-----|------------------|------------------------------------------------|-----------------|-------------|
| 法律知识记忆   | M-1 | 法律概念识别     | T3（法律术语关系构建）                        | 自定评估指标    | SLC         |
|                | M-2 | 法律规则记忆     | T11（法条条文学习）                           | 自定评估指标    | SLC         |
|                | M-3 | 法律时效知识     | T11（法条条文学习）                           | 准确率          | SLC         |
| 法律知识理解   | U-1 | 法律体系化理解   | T6（案件适用条例与罪名提取）                  | F1-Score        | MLC         |
|                | U-2 | 法律事实核验     | T2（智能法律咨询）                            | 自定评估指标    | SLC         |
|                | U-3 | 法律要素识别     | T1/T8（案件信息抽取）                         | F1-Score        | Extraction  |
|                | U-4 | 争议焦点识别     | T9（案件结果预测与理由）                      | 准确率          | MLC         |
| 法律知识应用   | A-1 | 多跳推理         | T10（法考真题解题与讲解）                     | 准确率          | SLC         |
|                | A-2 | 法律文书生成     | T8（起诉状/合同草案生成）                     | 自定评估指标    | Generation  |
|                | A-3 | 法律咨询生成     | T5（术语场景化应用教学）                      | 准确率          | Generation  |

### 1. 法律知识记忆类

考察模型对条文、概念等法律基础知识的**记忆与再现能力**，对应文件：

- `M-1.jsonl`
- `M-2.jsonl`
- `M-3.jsonl`

### 2. 法律知识理解类

考察模型对法律文本、案例要点等内容的**理解与归纳能力**，对应文件：

- `U-1.jsonl`
- `U-2.jsonl`
- `U-3.jsonl`
- `U-4.jsonl`

### 3. 法律知识应用类

考察模型在具体情境下对法律规则的**推理与适用能力**，对应文件：

- `A-1.jsonl`
- `A-2.jsonl`
- `A-3.jsonl`

> 说明：每个 `.jsonl` 文件代表一个独立评测任务，其格式及字段含义可参考 `data/` 目录中的示例与脚本实现。

---

## 使用方法概览

评测流程主要分为两步：

1. **模型推理**：对基准数据集进行问答，生成模型预测结果；
2. **计算得分**：基于预测结果和标准答案，计算各任务及整体评测指标。

根据模型部署方式的不同，Newtouch-LawBench-V1 支持：

- 本地模型评测（如本地部署的 LLM）；
- 基于 ModelScope API 的在线模型评测。

下面分别说明两种方式的使用方法。

---

## 一、模型推理

### 1. 本地模型评测

若模型已在本地环境中部署，可使用 `scripts/Local_model_evaluation.py`：

```bash
python scripts/Local_model_evaluation.py \
    --input_dir ./data \
    --output_dir ./output/prediction/test
```

参数说明：

- `--input_dir`：评测数据所在目录，通常为 `./data`；
- `--output_dir`：模型预测结果输出目录，如 `./output/prediction/test`。  
  - 运行完成后，会在该目录下生成形如 `pre-*.jsonl` 的预测文件（与任务文件一一对应）。

> 提示：你可以根据实际情况，在 `Local_model_evaluation.py` 中自定义本地模型的加载与推理逻辑（如调用不同框架 / 模型接口）。

---

### 2. ModelScope API 评测

若模型部署在 [ModelScope](https://modelscope.cn/) 平台，可使用 `scripts/Modelscope_evaluation.py`：

```bash
python scripts/Modelscope_evaluation.py \
    --input_dir ./data \
    --output_dir ./output/prediction/test \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --api_key "在此处填入您的ModelScope Token" \
    --max_retries 5 \
    --retry_delay 2.0 \
    --request_interval 1.0
```

关键参数说明：

- `--model`：待评测模型在 ModelScope 上的 **模型 ID**（如 `Qwen/Qwen3-Next-80B-A3B-Instruct`）；
- `--api_key`：ModelScope API 访问密钥；
- `--max_retries`：当调用失败时的最大重试次数；
- `--retry_delay`：两次重试之间的延时（秒）；
- `--request_interval`：请求间隔时间（秒），用于控制 QPS。

运行结束后，同样会在 `--output_dir` 下生成各任务的 `pre-*.jsonl` 预测文件。

---

## 二、计算得分

完成模型推理后，`output/prediction/test` 目录中应包含若干个 `pre-*.jsonl` 文件，每个文件对应一个评测任务的模型预测结果。之后可以使用项目提供的计分脚本计算得分。

### 1. 一键计算所有任务得分

项目提供 `scripts/calculate/run_all_calculate.sh` 脚本，可自动遍历预测文件并调用对应任务的评估脚本：

```bash
./scripts/calculate/run_all_calculate.sh
```

默认行为：

- 扫描 `output/prediction/test` 目录下的 `pre-*.jsonl` 文件；
- 为每个任务调用相应的 `calculate_*.py` 或专用评估脚本；
- 将结果写入对应输出目录（如 `output/prediction/test/M1/` 等）。

> 若你修改了输出目录结构或文件命名，请同步更新 `run_all_calculate.sh` 中的路径配置。

---

### 2. 手动计算单个任务得分

你也可以只对单一任务进行评估。例如，对记忆任务 **M-2** 计算得分：

```bash
python scripts/calculate/calculate_M-2.py \
    --input_dir output/prediction/test
```

- `--input_dir`：包含 `pre-M-2.jsonl` 的预测结果目录。

对于部分任务（如 **M-1**），使用了单独的评估流程和脚本；此时请参考 `readme.txt` 或脚本注释。下面是一个 M-1 的评估示例。

---

### 3. 示例：M-1 任务专用评估流程

以使用镜像下载 Hugging Face 模型并评估 M-1 为例：

```bash
# 可选：设置 Hugging Face 镜像，加速模型下载
export HF_ENDPOINT=https://hf-mirror.com

# 运行 M-1 任务的专用评估脚本
python scripts/calculate/M1_test/M1_eva.py \
  --eval output/prediction/qwen2.5-32b/pre-M-1.jsonl \
  --out_dir output/prediction/qwen2.5-32b/M1 \
  --progress_every 50
```

参数说明：

- `--eval`：M-1 任务的模型预测结果文件（`pre-M-1.jsonl`）；
- `--out_dir`：M-1 评估结果输出目录；
- `--progress_every`：控制日志输出频率。

如需评估其他模型或修改路径，只需对应替换以上参数。

---

## 评测结果与指标

评估完成后，脚本会在输出目录中生成如下结果文件（以 M-1 为例）：

- 任务级结果目录：`output/prediction/<model_name>/M1/`
  - `report.csv`：该任务下各样本或子指标的详细得分；
  - `scored_predictions.jsonl`：附有评分信息的预测结果。
- 汇总结果文件（示例）：`evaluation.csv`
  - 汇总所有任务与维度的最终得分；可用于与其他模型进行统一对比。

---

## 环境与依赖

项目依赖的主要环境包括但不限于：

- Python 3.8+
- 常用科学计算与 NLP 相关依赖包（具体请参考 `scripts/` 中各脚本的 `import`）

建议创建独立虚拟环境，并在项目根目录下执行：

```bash
pip install -r requirements.txt
```

---

## 引用与致谢

如果本项目对你的研究或产品开发有帮助，欢迎在论文或报告中引用 Newtouch-LawBench-V1，并在相关材料中注明：

> 本工作基于 Newtouch-LawBench-V1 法律大模型评测基准进行评测。

同时，感谢社区在法律 NLP、法律智能体和大模型评测方向的相关开源工作，为本基准的设计与实现提供了重要参考。

---

## 反馈与贡献

- 如在使用过程中遇到问题，欢迎通过 Issue / 邮件等方式反馈；
- 欢迎提交 Pull Request 以完善数据集、增加新任务或改进评测脚本。

我们期待与社区共同推动法律人工智能技术的透明评测与健康发展。