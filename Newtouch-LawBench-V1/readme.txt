python scripts/Local_model_evaluation.py \
    --input_dir /home/ubuntu/opencompass/customs/data/test \
    --output_dir /home/ubuntu/opencompass/customs/output/prediction/test

python Modelscope_evaluation.py \
    --input_dir ./data/input \
    --output_dir ./data/output \
    --model Qwen/Qwen3-Next-80B-A3B-Instruct \
    --api_key your_actual_modelscope_token_here \
    --max_retries 5 \
    --retry_delay 2.0 \
    --request_interval 1.0

./run_all_calculate.sh

python scripts/calculate/calculate_M-2.py     --input_dir output/prediction/test

export HF_ENDPOINT=https://hf-mirror.com
python scripts/calculate/M1_test/M1_eva.py \
  --eval output/prediction/qwen2.5-32b/pre-M-1.jsonl \
  --out_dir output/prediction/qwen2.5-32b/M1 \
  --progress_every 50