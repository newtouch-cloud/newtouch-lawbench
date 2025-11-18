# Newtouch-LawBench-V1 法律大模型评测基准

`Newtouch-LawBench-V1` 是一个用于评测大语言模型在法律领域能力的基准测试套件。它包含了一系列精心设计的任务，旨在全面、客观地评估模型在法律知识、逻辑推理和实际应用等方面的综合表现。

## 项目结构

```
.
├── data/              # 评测数据集，包含多个任务的 .jsonl 文件
├── scripts/           # 评测和计算得分的脚本
├── output/            # 存放模型预测和最终的评测结果
└── readme.txt         # 原始命令说明
```

## 数据集

本项目包含多个评测任务，数据集位于 `data/` 目录下，以 `.jsonl` 格式存储。数据集分为三大类，共10个子任务：

- **法律知识记忆类:** `M-1.jsonl`, `M-2.jsonl`, `M-3.jsonl`
- **法律知识理解类:** `U-1.jsonl`, `U-2.jsonl`, `U-3.jsonl`, `U-4.jsonl`
- **法律知识应用类:** `A-1.jsonl`, `A-2.jsonl`, `A-3.jsonl`

每个文件代表一个独立的评测任务。

## 使用方法

评测流程主要分为两步：
1.  **模型推理：** 使用评测脚本对指定模型进行提问，并生成预测结果。
2.  **计算得分：** 对生成的预测结果进行分析和计分，评估模型表现。

### 1. 模型推理

您可以根据模型部署的方式选择本地评测或基于 ModelScope API 的评测。

#### 本地模型评测

对于本地部署的模型，请使用 `Local_model_evaluation.py` 脚本。

```bash
python scripts/Local_model_evaluation.py \
    --input_dir ./data \
    --output_dir ./output/prediction/test
```
- `--input_dir`: 指向包含评测数据的目录。
- `--output_dir`: 用于存放模型生成的预测结果文件。

#### ModelScope API 评测

如果您的模型部署在 ModelScope 平台，请使用 `Modelscope_evaluation.py` 脚本。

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
- `--model`: 指定要评测的 ModelScope 模型ID。
- `--api_key`: 您的 ModelScope API 密钥。

### 2. 计算得分

模型推理完成后，会在输出目录（例如 `output/prediction/test`）下生成 `pre-*.jsonl` 格式的预测文件。接下来，您可以运行计算脚本来评估这些预测结果。

#### 自动计算所有任务得分

项目提供了一个便捷的 shell 脚本 `run_all_calculate.sh` 来自动执行所有任务的计分。

```bash
# 运行脚本
./scripts/calculate/run_all_calculate.sh
```
该脚本会自动为 `output/prediction/test` 目录下的每个预测文件调用对应的计分程序。

#### 手动计算单个任务得分

您也可以针对单个任务手动执行计分。例如，计算 `M-2` 任务的得分：

```bash
python scripts/calculate/calculate_M-2.py --input_dir output/prediction/test
```

部分任务（如 `M-1`）可能需要特定的评估脚本，请参考 `readme.txt` 中的示例命令：

```bash
# 设置镜像，加速Hugging Face模型下载（如果需要）
export HF_ENDPOINT=https://hf-mirror.com

# 运行 M-1 任务的特定评估脚本
python scripts/calculate/M1_test/M1_eva.py \
  --eval output/prediction/qwen2.5-32b/pre-M-1.jsonl \
  --out_dir output/prediction/qwen2.5-32b/M1 \
  --progress_every 50
```

## 评测结果

评估完成后，结果（如 `report.csv` 和 `scored_predictions.jsonl`）将保存在指定的输出目录中（例如 `output/prediction/test/M1/`）。`evaluation.csv` 文件会汇总所有任务的最终得分。

