#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
递归批量重算 output 下所有模型目录的 U-2 / A-2 分数。

识别规则：
- 从 --output_root 开始递归查找 pre-U-2.jsonl / pre-A-2.jsonl；
- 只要某个目录下存在其中任一文件，就视为一个模型结果目录；
- model_name 使用相对于 output_root 的路径，避免多层目录或同名模型混淆。

示例：
python scripts/calculate/batch_recalculate_U2_A2.py --mode judge --resume --concurrency 5
python scripts/calculate/batch_recalculate_U2_A2.py --mode score_only
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from llm_judge_weighted import evaluate_file  # noqa: E402


TASK_FILES = {
    "U-2": "pre-U-2.jsonl",
    "A-2": "pre-A-2.jsonl",
}


def clean_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def safe_model_name_from_path(model_dir: Path, output_root: Path) -> str:
    """
    模型名严格取 output_root 下相对路径。
    例如：
    output/Qwen3/pre-U-2.jsonl -> Qwen3
    output/group1/Qwen3/pre-U-2.jsonl -> group1/Qwen3

    这样不会把不同层级下的同名模型混在一起。
    """
    rel = model_dir.resolve().relative_to(output_root.resolve())
    return rel.as_posix()


def model_name_for_filename(model_name: str) -> str:
    return (
        model_name.replace("/", "__")
        .replace("\\", "__")
        .replace(" ", "_")
        .replace(":", "_")
    )


def discover_model_dirs(output_root: Path) -> List[Tuple[str, Path, Dict[str, Path]]]:
    """
    递归发现所有包含 pre-U-2.jsonl 或 pre-A-2.jsonl 的目录。
    返回：
    [
      (model_name, model_dir, {"U-2": path, "A-2": path}),
      ...
    ]
    """
    if not output_root.exists():
        raise FileNotFoundError(f"output_root 不存在：{output_root}")

    found: Dict[Path, Dict[str, Path]] = {}

    for task_id, filename in TASK_FILES.items():
        for p in output_root.rglob(filename):
            if not p.is_file():
                continue

            # 排除明显的中间输出目录，避免误扫。
            parts = set(p.parts)
            if "__pycache__" in parts:
                continue

            model_dir = p.parent
            found.setdefault(model_dir, {})[task_id] = p

    results: List[Tuple[str, Path, Dict[str, Path]]] = []
    for model_dir in sorted(found.keys(), key=lambda x: x.resolve().as_posix()):
        try:
            model_name = safe_model_name_from_path(model_dir, output_root)
        except ValueError:
            # 理论上不会发生，兜底用目录名。
            model_name = model_dir.name
        results.append((model_name, model_dir, found[model_dir]))

    return results


def match_model_filter(model_name: str, filters: Optional[Sequence[str]]) -> bool:
    """
    支持两种匹配：
    - 完整相对路径匹配：group1/Qwen3
    - basename 匹配：Qwen3
    """
    if not filters:
        return True
    base = Path(model_name).name
    return model_name in filters or base in filters


def should_skip_model(model_name: str, skips: Optional[Sequence[str]]) -> bool:
    if not skips:
        return False
    base = Path(model_name).name
    return model_name in skips or base in skips


def get_summary_value(summary: Dict[str, Any], *keys: str, default: Any = "") -> Any:
    for k in keys:
        if k in summary:
            return summary[k]
    return default


def status_from_summary(summary: Optional[Dict[str, Any]]) -> str:
    if not summary:
        return "MISSING"
    fail_count = get_summary_value(summary, "fail_count", default=0)
    valid_count = get_summary_value(summary, "valid_count", default=0)
    sample_count = get_summary_value(summary, "sample_count", default="")
    try:
        fail_count_int = int(fail_count)
    except Exception:
        fail_count_int = 0
    try:
        valid_count_int = int(valid_count)
    except Exception:
        valid_count_int = 0

    if valid_count_int == 0:
        return "ALL_FAILED"
    if fail_count_int > 0:
        return "PARTIAL"
    if sample_count != "" and str(valid_count) != str(sample_count):
        return "PARTIAL"
    return "OK"


def write_batch_report(report_file: Path, rows: List[Dict[str, Any]]) -> None:
    report_file.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "model_name",
        "model_dir",
        "U-2_score_0_10",
        "U-2_score_0_100",
        "U-2_valid_count",
        "U-2_fail_count",
        "U-2_status",
        "A-2_score_0_10",
        "A-2_score_0_100",
        "A-2_valid_count",
        "A-2_fail_count",
        "A-2_status",
        "U2_A2_mean_0_10",
        "U2_A2_mean_0_100",
        "updated_at",
    ]

    with report_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_eval_args(
    *,
    task_id: str,
    input_path: Path,
    mode: str,
    args: argparse.Namespace,
) -> SimpleNamespace:
    judge_api_url = args.judge_api_url or os.environ.get("JUDGE_API_URL", "")
    judge_api_key = args.judge_api_key if args.judge_api_key is not None else os.environ.get("JUDGE_API_KEY", "")
    judge_model = args.judge_model or os.environ.get("JUDGE_MODEL", "")

    if mode == "judge":
        if not judge_api_url:
            raise ValueError("缺少 Judge API URL。请设置 --judge_api_url 或环境变量 JUDGE_API_URL。")
        if not judge_model:
            raise ValueError("缺少 Judge 模型名。请设置 --judge_model 或环境变量 JUDGE_MODEL。")

    return SimpleNamespace(
        input_dir=str(input_path),
        output_dir=None,
        task_id=task_id,
        judge_api_url=judge_api_url,
        judge_api_key=judge_api_key,
        judge_model=judge_model,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        timeout=args.timeout,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        request_interval=args.request_interval,
        extra_body=args.extra_body,
        resume=args.resume,
        score_only=(mode == "score_only"),
        recompute_only=(mode == "score_only"),
        limit=args.limit,
        concurrency=args.concurrency,
    )


def run_one_task(
    *,
    model_name: str,
    model_dir: Path,
    task_id: str,
    input_path: Path,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    print(f"\n模型：{model_name}", flush=True)
    print(f"目录：{model_dir}", flush=True)
    print(f"任务：{task_id}", flush=True)
    print(f"输入：{input_path}", flush=True)

    eval_args = build_eval_args(
        task_id=task_id,
        input_path=input_path,
        mode=args.mode,
        args=args,
    )
    return evaluate_file(eval_args)


def make_row(
    model_name: str,
    model_dir: Path,
    u2_summary: Optional[Dict[str, Any]],
    a2_summary: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    def score(summary: Optional[Dict[str, Any]], key: str) -> Any:
        if not summary:
            return ""
        return get_summary_value(summary, key, default="")

    u2_10 = score(u2_summary, "weighted_average_0_10")
    u2_100 = score(u2_summary, "weighted_average_0_100")
    a2_10 = score(a2_summary, "weighted_average_0_10")
    a2_100 = score(a2_summary, "weighted_average_0_100")

    nums_10 = []
    nums_100 = []
    for v in [u2_10, a2_10]:
        try:
            nums_10.append(float(v))
        except Exception:
            pass
    for v in [u2_100, a2_100]:
        try:
            nums_100.append(float(v))
        except Exception:
            pass

    mean_10 = sum(nums_10) / len(nums_10) if nums_10 else ""
    mean_100 = sum(nums_100) / len(nums_100) if nums_100 else ""

    return {
        "model_name": model_name,
        "model_dir": str(model_dir),
        "U-2_score_0_10": u2_10,
        "U-2_score_0_100": u2_100,
        "U-2_valid_count": score(u2_summary, "valid_count"),
        "U-2_fail_count": score(u2_summary, "fail_count"),
        "U-2_status": status_from_summary(u2_summary),
        "A-2_score_0_10": a2_10,
        "A-2_score_0_100": a2_100,
        "A-2_valid_count": score(a2_summary, "valid_count"),
        "A-2_fail_count": score(a2_summary, "fail_count"),
        "A-2_status": status_from_summary(a2_summary),
        "U2_A2_mean_0_10": mean_10,
        "U2_A2_mean_0_100": mean_100,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="递归批量重算 output 下所有模型的 U-2 / A-2 分数。")

    parser.add_argument("--output_root", default="output", help="要递归遍历的 output 根目录，默认 output。")
    parser.add_argument("--mode", choices=["score_only", "judge"], default="score_only", help="score_only=只按已有维度分重算；judge=重新调用 Judge API。")
    parser.add_argument("--report_file", default=None, help="总汇总 CSV 输出路径。默认 output/u2_a2_batch_scores_时间.csv。")

    parser.add_argument("--only_models", nargs="*", default=None, help="只处理指定模型。可填 output 下相对路径或最后一级目录名。")
    parser.add_argument("--skip_models", nargs="*", default=None, help="跳过指定模型。可填 output 下相对路径或最后一级目录名。")

    parser.add_argument("--resume", action="store_true", help="judge 模式下跳过已有成功项，重跑失败/缺失项。")
    parser.add_argument("--limit", type=int, default=None, help="每个任务最多处理前 N 条，用于测试。")
    parser.add_argument("--concurrency", type=int, default=1, help="Judge API 并发数，仅 judge 模式生效。建议 3-8。")
    parser.add_argument("--fail_fast", action="store_true", help="遇到任一模型/任务失败立即退出。默认记录错误并继续。")

    parser.add_argument("--judge_api_url", default=None, help="Judge API URL；也可用 JUDGE_API_URL。")
    parser.add_argument("--judge_api_key", default=None, help="Judge API KEY；也可用 JUDGE_API_KEY。")
    parser.add_argument("--judge_model", default=None, help="Judge 模型名；也可用 JUDGE_MODEL。")

    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_sleep", type=float, default=1.5)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--request_interval", type=float, default=0)
    parser.add_argument("--extra_body", default="{}", help="额外请求体 JSON 字符串，例如 '{\"top_p\": 0.8}'。")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)

    if args.report_file:
        report_file = Path(args.report_file)
    else:
        report_file = output_root / f"u2_a2_batch_scores_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

    discovered = discover_model_dirs(output_root)

    filtered: List[Tuple[str, Path, Dict[str, Path]]] = []
    for model_name, model_dir, task_paths in discovered:
        if not match_model_filter(model_name, args.only_models):
            continue
        if should_skip_model(model_name, args.skip_models):
            continue
        filtered.append((model_name, model_dir, task_paths))

    print("=" * 80, flush=True)
    print(f"output_root: {output_root.resolve()}", flush=True)
    print(f"发现模型目录数: {len(discovered)}", flush=True)
    print(f"本次处理模型数: {len(filtered)}", flush=True)
    print(f"模式: {args.mode}", flush=True)
    print(f"并发: {args.concurrency}", flush=True)
    print(f"总报告: {report_file}", flush=True)
    print("=" * 80, flush=True)

    if not filtered:
        print("没有发现可处理模型目录。请检查 output_root 下是否存在 pre-U-2.jsonl / pre-A-2.jsonl。", flush=True)
        return

    rows: List[Dict[str, Any]] = []

    for idx, (model_name, model_dir, task_paths) in enumerate(filtered, start=1):
        print("\n" + "#" * 80, flush=True)
        print(f"[{idx}/{len(filtered)}] 处理模型: {model_name}", flush=True)
        print("#" * 80, flush=True)

        u2_summary: Optional[Dict[str, Any]] = None
        a2_summary: Optional[Dict[str, Any]] = None

        try:
            if "U-2" in task_paths:
                u2_summary = run_one_task(
                    model_name=model_name,
                    model_dir=model_dir,
                    task_id="U-2",
                    input_path=task_paths["U-2"],
                    args=args,
                )
            else:
                print(f"模型 {model_name} 缺少 pre-U-2.jsonl，跳过 U-2。", flush=True)

            if "A-2" in task_paths:
                a2_summary = run_one_task(
                    model_name=model_name,
                    model_dir=model_dir,
                    task_id="A-2",
                    input_path=task_paths["A-2"],
                    args=args,
                )
            else:
                print(f"模型 {model_name} 缺少 pre-A-2.jsonl，跳过 A-2。", flush=True)

        except Exception as exc:
            print(f"模型 {model_name} 处理失败：{type(exc).__name__}: {exc}", flush=True)
            if args.fail_fast:
                raise

        row = make_row(model_name, model_dir, u2_summary, a2_summary)
        rows.append(row)
        write_batch_report(report_file, rows)
        print(f"已更新总报告：{report_file}", flush=True)

    print("\n全部完成。", flush=True)
    print(f"总报告：{report_file}", flush=True)


if __name__ == "__main__":
    main()
