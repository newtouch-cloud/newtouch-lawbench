# Newtouch-LawBench

Newtouch-LawBench is a diagnostic benchmark for evaluating large language models in Chinese statutory-law settings. It organizes legal capability into three cognitive levels—memorization, understanding, and application—and contains 7,673 instances across ten tasks.

**Paper:** [Diagnosing Chinese Legal LLMs Across Memorization, Understanding, and Application: The Newtouch-LawBench Benchmark](https://ieeexplore.ieee.org/document/11683426)

![Newtouch-LawBench framework](assets/benchmark_framework.png)

## Benchmark Tasks

| Level | ID | Task | Instances | Metric | Paradigm |
|---|---|---|---:|---|---|
| Memorization (L1) | M-1 | Legal Concept Identification | 500 | ROUGE-L Recall | Generation |
| Memorization (L1) | M-2 | Legal Rule Memorization | 2,000 | ROUGE-L F1 | Generation |
| Memorization (L1) | M-3 | Temporal-Anchor Legal Facts | 300 | Accuracy | Single-label classification |
| Understanding (L2) | U-1 | Statutory Basis Extraction | 300 | F1 | Generation |
| Understanding (L2) | U-2 | Legal Fact Verification | 1,000 | ECLQS | Generation |
| Understanding (L2) | U-3 | Legal Element Extraction | 1,000 | F1 | Extraction |
| Understanding (L2) | U-4 | Disputed Issue Identification | 1,000 | Accuracy | Single-label classification |
| Application (L3) | A-1 | Multi-hop Reasoning | 945 | Accuracy | Single-label classification |
| Application (L3) | A-2 | Legal Document Generation | 200 | ECLQS | Generation |
| Application (L3) | A-3 | Criminal Charge Prediction | 428 | Exact-match Accuracy | Constrained generation |

Each task is stored as a JSONL file under `data/`. The `question` field contains the complete task instruction and input, and the `answer` field contains the reference answer.

## Evaluation Metrics

M-1 and M-2 use character-level ROUGE-L. M-3, U-4, and A-1 use exact single-label accuracy after deterministic normalization. U-1 uses set-based F1 over statutory references. U-3 uses field-level matching with task-specific normalization. A-3 uses normalized exact-match accuracy.

U-2 and A-2 use the Expert-Calibrated Legal Quality Score (ECLQS). The evaluator assigns six task-specific dimension scores on a 0–10 scale. The dimensions are aggregated using non-negative weights fitted from scores provided by 17 participating judges, then mapped to a 0–100 scale. The selected evaluator is `doubao-seed-2-0-pro-260215`.

The released ECLQS summaries are provided in:

- `results/eclqs/dimension_weights_and_bootstrap.csv`
- `results/eclqs/calibration_diagnostics.csv`
- `results/eclqs/evaluator_selection_summary.csv`

## Installation

The final experiments used Python 3.12.12 with the package versions recorded in `environment/requirements-lock.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r environment/requirements-lock.txt
```

## Model Inference

Newtouch-LawBench provides two inference entry points:

- `scripts/API_evaluation.py` for hosted OpenAI-compatible APIs;
- `scripts/Local_model_evaluation.py` for self-hosted OpenAI-compatible endpoints, including vLLM.

The two scripts use the same command-line interface, request format, generation settings, timeout handling, retry policy, output schema, and file-naming rules. The separate entry points are retained only to make hosted and self-hosted evaluation workflows explicit.

### Unified Inference Configuration

| Setting | Value |
|---|---|
| System message | `You are a helpful assistant.` |
| Temperature | `0.1` |
| Maximum generated tokens | `4096` |
| Streaming | Enabled |
| Default maximum retries | `3` |
| Default retry delay | `1.0` second |
| Default request interval | `0.5` second |
| Default per-sample timeout | `120` seconds |

The generation settings above are fixed in both scripts to preserve a consistent evaluation protocol. When a streaming response exceeds the configured timeout, the script stops reading the stream, preserves the content received up to that point, and marks the response with `[TRUNCATED_BY_TIMEOUT]`.

### Common Command-Line Parameters

| Parameter | Required | Default or environment variable | Description |
|---|---:|---|---|
| `--input_dir` | Yes | — | Directory containing benchmark JSONL files. |
| `--output_dir` | Yes | — | Directory in which prediction JSONL files are written. |
| `--base_url` | Yes unless set by environment | `OPENAI_BASE_URL` | OpenAI-compatible API base URL, normally ending in `/v1`. |
| `--api_key` | No | `OPENAI_API_KEY`; otherwise `EMPTY` | API key. Self-hosted endpoints that do not authenticate may use `EMPTY`. |
| `--model` | Yes unless set by environment | `MODEL_NAME` | Exact model identifier exposed by the endpoint. |
| `--max_retries` | No | `3` | Maximum number of attempts for each sample. |
| `--retry_delay` | No | `1.0` | Delay in seconds between retry attempts. |
| `--request_interval` | No | `0.5` | Delay in seconds between completed samples. |
| `--timeout` | No | `120` | Maximum streaming time in seconds for one sample. |

### Hosted OpenAI-Compatible API

```bash
export OPENAI_BASE_URL="https://<provider>/v1"
export OPENAI_API_KEY="<api-key>"
export MODEL_NAME="<exact-model-identifier>"

python scripts/API_evaluation.py \
  --input_dir ./data \
  --output_dir ./output/<model-name> \
  --base_url "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --model "$MODEL_NAME" \
  --max_retries 3 \
  --retry_delay 1.0 \
  --request_interval 0.5 \
  --timeout 120
```

### Self-Hosted vLLM or Other Local Endpoint

Start an OpenAI-compatible model server and use its API base URL and exact served model identifier. For an endpoint that does not require authentication, set the API key to `EMPTY`.

```bash
export OPENAI_BASE_URL="http://<host>:<port>/v1"
export OPENAI_API_KEY="EMPTY"
export MODEL_NAME="<exact-served-model-identifier>"

python scripts/Local_model_evaluation.py \
  --input_dir ./data \
  --output_dir ./output/<model-name> \
  --base_url "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --model "$MODEL_NAME" \
  --max_retries 3 \
  --retry_delay 1.0 \
  --request_interval 0.5 \
  --timeout 120
```

The `--base_url` value must identify the API root, such as `http://127.0.0.1:8000/v1`, rather than the full `/chat/completions` route.

Both inference scripts process all JSONL files found in `--input_dir` and generate `pre-<task>.jsonl` prediction files in the selected output directory. API URLs, credentials, and model identifiers may be supplied either through the command line or through the environment variables shown above.

## Scoring

U-2 and A-2 require an OpenAI-compatible evaluator endpoint:

```bash
export JUDGE_API_URL="https://<provider>/v1/chat/completions"
export JUDGE_API_KEY="<api-key>"
export JUDGE_MODEL="doubao-seed-2-0-pro-260215"
```

Run all ten scoring scripts sequentially:

```bash
bash scripts/calculate/run_all_calculate.sh ./output/<model-name>
```

Individual tasks can also be scored directly:

```bash
python scripts/calculate/calculate_M-2.py \
  --input_dir ./output/<model-name>/pre-M-2.jsonl

python scripts/calculate/calculate_U-2.py \
  --input_dir ./output/<model-name>/pre-U-2.jsonl
```

For U-2 and A-2, the scoring output includes dimension-level scores, the weighted instance score, the evaluator identifier, the weight version, the raw evaluator response, and any error record.

## Reported Results

The complete task-level results for all 14 evaluated models are available in `results/benchmark_results.csv`. Macro Overall is the task-balanced average across the ten tasks. Instance-Weighted Overall weights each task by its number of benchmark instances.

| Model | Macro Overall | Instance-Weighted Overall |
|---|---:|---:|
| Kimi-K2-Instruct-0905 | 76.13 | 71.80 |
| Kimi-K2.5 | 74.68 | 72.15 |
| Qwen-Long | 74.43 | 69.01 |
| Qwen3-next-80b-a3b-instruct | 72.41 | 67.45 |
| DeepSeek-V3.2 | 69.47 | 63.17 |
| Qwen3-30B-A3B | 68.58 | 61.94 |
| GLM-4.5-Air | 67.77 | 61.03 |
| Qwen2.5-72B-Instruct | 66.55 | 61.02 |
| Qwen2.5-32B-Instruct | 64.35 | 59.83 |
| Ling-flash-2.0 | 62.43 | 56.57 |
| Qwen2.5-14B-Instruct | 61.17 | 58.09 |
| Xiaomi-Mimo | 59.26 | 54.78 |
| Qwen2.5-7B-Instruct | 55.68 | 51.64 |
| Ling-mini-2.0 | 44.59 | 43.89 |

![Capability radar](assets/capability_radar.png)

![Qwen2.5 scaling trends](assets/scaling_trends.png)

## Repository Structure

```text
.
├── assets/
├── data/
├── environment/
│   ├── requirements-lock.txt
│   └── runtime.txt
├── results/
│   ├── benchmark_results.csv
│   └── eclqs/
│       ├── calibration_diagnostics.csv
│       ├── dimension_weights_and_bootstrap.csv
│       └── evaluator_selection_summary.csv
├── scripts/
│   ├── API_evaluation.py
│   ├── Local_model_evaluation.py
│   └── calculate/
├── LICENSE.txt
├── README.md
└── requirements.txt
```

## Reproducibility Notes

- `API_evaluation.py` and `Local_model_evaluation.py` use the same request and generation protocol. Results from hosted and self-hosted endpoints remain comparable only when the served model implementation and exact model identifier are also equivalent.
- API URLs, credentials, and model identifiers are supplied at runtime and are not embedded in the repository.
- Provider-side and self-hosted model implementations may change over time. Record the exact model identifier, serving configuration, software version, and access date for each evaluation.
- The main results use task-balanced Macro Overall for capability profiling. Instance-weighted scores are provided as a supplementary aggregate.
- The ECLQS calibration files contain aggregate statistics only; individual judge identities and per-judge raw scores are not released.

## Citation

```bibtex
@misc{lin2026newtouchlawbench,
  title  = {Diagnosing Chinese Legal LLMs Across Memorization, Understanding, and Application: The Newtouch-LawBench Benchmark},
  author = {Lin, Ruochen and Zhang, Lekang and Wang, Hao and Liao, Xinyu and Lu, Zexin and Su, Yijie},
  year   = {2026},
  url    = {https://github.com/newtouch-cloud/newtouch-lawbench}
}
```

## License

Newtouch-LawBench uses a repository-level dual-license structure:

- Source code and software-related files, including `scripts/`, `environment/`, `requirements.txt`, and `.gitignore`, are licensed under the Apache License 2.0.
- Benchmark data, annotations, documentation, figures, and aggregate results in `data/`, `results/`, `assets/`, and `README.md` are licensed under the Creative Commons Attribution 4.0 International License, but only to the extent that the Newtouch-LawBench Authors and Contributors own or are authorized to license the applicable rights.
- Third-party materials remain subject to their original licenses and terms and are not relicensed by this repository.
- The licenses do not grant permission to process personal information unlawfully or to infringe privacy, publicity, confidentiality, trademark, or other rights.

The requested attribution for licensed benchmark materials is:

> Newtouch-LawBench, Newtouch-LawBench Authors and Contributors, 2026, licensed under CC BY 4.0.

The complete license notice and the full texts of Apache License 2.0 and CC BY 4.0 are provided in [`LICENSE.txt`](LICENSE.txt).
