#!/bin/bash
# Script to run all calculate_M, calculate_U, and calculate_A scripts in sequence
# Usage: ./run_all_calculate.sh

INPUT_DIR="/home/ubuntu/Newtouch-LawBench-V1/output/prediction/test"
BASE_DIR="/home/ubuntu/Newtouch-LawBench-V1/scripts/calculate"

echo "Starting sequential execution of calculate scripts..."
echo "Input directory: $INPUT_DIR"
echo "Base script directory: $BASE_DIR"
echo "========================================"

# Run calculate_M-1.py
echo "Running calculate_M-1.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_M-1.py" --eval "$INPUT_DIR/pre-M-1.jsonl" --out_dir "$INPUT_DIR/M1" --progress_every 50
if [ $? -eq 0 ]; then
    echo "calculate_M-1.py completed successfully."
else
    echo "calculate_M-1.py failed. Exiting."
    exit 1
fi

# Run calculate_M-2.py
echo "Running calculate_M-2.py..."
export HF_ENDPOINT=https://hf-mirror.com
python "$BASE_DIR/calculate_M-2.py" --eval "$INPUT_DIR/pre-M-2.jsonl" --out_dir "$INPUT_DIR/M2" --progress_every 50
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
python "$BASE_DIR/calculate_U-2.py" --eval "$INPUT_DIR/pre-U-2.jsonl" --out_dir "$INPUT_DIR/U2" --progress_every 50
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
python "$BASE_DIR/calculate_A-2.py" --eval "$INPUT_DIR/pre-A-2.jsonl" --out_dir "$INPUT_DIR/pre-A-2" --progress_every 50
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