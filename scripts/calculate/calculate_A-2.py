# -*- coding: utf-8 -*-
"""Calculate A-2 by LLM-as-a-Judge dimensional scoring + judge-calibrated weights.

兼容原始调用方式：
python scripts/calculate/calculate_A-2.py --input_dir ./output/<model>/pre-A-2.jsonl

新增参数见：python scripts/calculate/calculate_A-2.py --help
"""
from llm_judge_weighted import main


if __name__ == "__main__":
    main("A-2")
