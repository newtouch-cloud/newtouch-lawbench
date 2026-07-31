#!/bin/bash
# Script to run all calculate_M, calculate_U, and calculate_A scripts in sequence
# Usage: ./run_all_calculate.sh MODEL_OUTPUT_PATH
# Example: ./scripts/calculate/run_all_calculate.sh ./output/deepseek-ai/DeepSeek-V3.2-Exp-silicon

INPUT_DIR=$1                    # 模型输出路径
BASE_DIR='./scripts/calculate'  # 评测脚本路径
# BASE_DIR=$2


# U-2/A-2 现已替换为 LLM-as-a-Judge 维度打分 + 17名法官权重加权总分。
# 运行前请设置以下环境变量，或手动调用 calculate_U-2.py / calculate_A-2.py 传参：
#   export JUDGE_API_URL="http://<host>:<port>/v1/chat/completions"
#   export JUDGE_API_KEY="<api-key>"        # 如果服务不需要鉴权，可留空
#   export JUDGE_MODEL="<judge-model-name>"

echo "Starting sequential execution of calculate scripts..."
echo "Input directory: $INPUT_DIR"
echo "Base script directory: $BASE_DIR"
echo "========================================"

# Run calculate_M-1.py
echo "Running calculate_M-1.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_M-1.py" --input_dir "$INPUT_DIR/pre-M-1.jsonl"
if [ $? -eq 0 ]; then
    echo "calculate_M-1.py completed successfully."
else
    echo "calculate_M-1.py failed. Exiting."
    exit 1
fi

# Run calculate_M-2.py
echo "Running calculate_M-2.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_M-2.py" --input_dir "$INPUT_DIR/pre-M-2.jsonl"
if [ $? -eq 0 ]; then
    echo "calculate_M-2.py completed successfully."
else
    echo "calculate_M-2.py failed. Exiting."
    exit 1
fi

# Run calculate_M-3.py
echo "Running calculate_M-3.py..."
python "$BASE_DIR/calculate_M-3.py" --input_dir "$INPUT_DIR"
if [ $? -eq 0 ]; then
    echo "calculate_M-3.py completed successfully."
else
    echo "calculate_M-3.py failed. Exiting."
    exit 1
fi

echo "M scripts completed. Starting U scripts..."
echo "========================================"

# Run calculate_U-1.py
echo "Running calculate_U-1.py..."
python "$BASE_DIR/calculate_U-1.py" --input_dir "$INPUT_DIR"
if [ $? -eq 0 ]; then
    echo "calculate_U-1.py completed successfully."
else
    echo "calculate_U-1.py failed. Exiting."
    exit 1
fi

# Run calculate_U-2.py
echo "Running calculate_U-2.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_U-2.py" --input_dir "$INPUT_DIR/pre-U-2.jsonl"
if [ $? -eq 0 ]; then
    echo "calculate_U-2.py completed successfully."
else
    echo "calculate_U-2.py failed. Exiting."
    exit 1
fi

# Run calculate_U-3.py
echo "Running calculate_U-3.py..."
python "$BASE_DIR/calculate_U-3.py" --input_dir "$INPUT_DIR"
if [ $? -eq 0 ]; then
    echo "calculate_U-3.py completed successfully."
else
    echo "calculate_U-3.py failed. Exiting."
    exit 1
fi

# Run calculate_U-4.py
echo "Running calculate_U-4.py..."
python "$BASE_DIR/calculate_U-4.py" --input_dir "$INPUT_DIR"
if [ $? -eq 0 ]; then
    echo "calculate_U-4.py completed successfully."
else
    echo "calculate_U-4.py failed. Exiting."
    exit 1
fi

echo "U scripts completed. Starting A scripts..."
echo "========================================"

# Run calculate_A-1.py
echo "Running calculate_A-1.py..."
python "$BASE_DIR/calculate_A-1.py" --input_dir "$INPUT_DIR" --filename "pre-A-1.jsonl"
if [ $? -eq 0 ]; then
    echo "calculate_A-1.py completed successfully."
else
    echo "calculate_A-1.py failed. Exiting."
    exit 1
fi

# Run calculate_A-2.py
echo "Running calculate_A-2.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_A-2.py" --input_dir "$INPUT_DIR/pre-A-2.jsonl"
if [ $? -eq 0 ]; then
    echo "calculate_A-2.py completed successfully."
else
    echo "calculate_A-2.py failed. Exiting."
    exit 1
fi

# Run calculate_A-3.py
echo "Running calculate_A-3.py..."
python "$BASE_DIR/calculate_A-3.py" --input_dir "$INPUT_DIR"
if [ $? -eq 0 ]; then
    echo "calculate_A-3.py completed successfully."
else
    echo "calculate_A-3.py failed. Exiting."
    exit 1
fi

echo "========================================"
echo "All calculate scripts completed successfully!"