import json
import argparse
import csv
from pathlib import Path
from typing import List, Dict, Set
from datetime import datetime
import re


def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def normalize_item(item: str) -> str:
    """
    标准化条文项：
    1. 去首尾空白
    2. 移除末尾的款次部分（例如：第×款）
    3. 去除所有空白字符（可选，看你需求，这里保留）
    """
    item = item.strip()
    # 使用正则移除末尾的“第[汉字数字]+款”
    # 汉字数字：零一二三四五六七八九十百千
    pattern = r'第[零一二三四五六七八九十百千]+款$'
    normalized = re.sub(pattern, '', item)
    # 如需更激进的标准化（去掉所有空格），可打开下面一行
    # normalized = re.sub(r'\s+', '', normalized)
    return normalized


def parse_items(s: str) -> Set[str]:
    """
    解析字符串为标准化条文项集合

    注意：
    - 真实数据里分隔符可能是：
      顿号“、”、中文逗号“，”、英文逗号“,”、分号“；;”、换行等
    - 这里用正则一次性拆开，避免只按“、”导致整串被当成一项
    """
    if not s:
        return set()
    # 用正则按多个分隔符拆分：顿号、中文逗号、英文逗号、分号、竖线、换行等
    parts = re.split(r'[、，,；;|\n]+', s)
    items = [p.strip() for p in parts if p.strip()]
    return {normalize_item(item) for item in items}


def calculate_f1_score(ground_truths: List[str], predictions: List[str]) -> Dict:
    """计算F1-score（基于列表项的集合匹配，容忍款次差异）"""
    total_samples = len(ground_truths)
    true_positive = 0
    false_positive = 0
    false_negative = 0
    skipped_count = 0

    # 详细记录
    details = []

    for idx, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        # 清理空格（移除upper，因为中文无大写）
        gt_clean = gt.strip()
        pred_clean = pred.strip()

        if not gt_clean or not pred_clean:
            skipped_count += 1
            details.append({
                'index': idx + 1,
                'ground_truth': gt,
                'prediction': pred,
                'correct': False,
                'skipped': True,
                'tp': 0,
                'fp': 0,
                'fn': 0
            })
        else:
            gt_items: Set[str] = parse_items(gt_clean)
            pred_items: Set[str] = parse_items(pred_clean)

            intersection = gt_items & pred_items
            tp = len(intersection)
            fp = len(pred_items - gt_items)
            fn = len(gt_items - pred_items)

            true_positive += tp
            false_positive += fp
            false_negative += fn

            # is_correct: 如果完全匹配（全召回且无多余）
            is_correct = (fn == 0 and fp == 0)

            details.append({
                'index': idx + 1,
                'ground_truth': gt_clean,
                'prediction': pred_clean,
                'correct': is_correct,
                'skipped': False,
                'tp': tp,
                'fp': fp,
                'fn': fn,
                'gt_items': list(gt_items),
                'pred_items': list(pred_items)
            })

    valid_samples = total_samples - skipped_count

    # 计算precision, recall, f1-score（基于项级）
    total_pred = true_positive + false_positive
    total_gt = true_positive + false_negative
    precision = (true_positive / total_pred) if total_pred > 0 else 0.0
    recall = (true_positive / total_gt) if total_gt > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        'total_samples': total_samples,
        'valid_samples': valid_samples,
        'skipped_samples': skipped_count,
        'true_positive': true_positive,
        'false_positive': false_positive,
        'false_negative': false_negative,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1_score': f1_score * 100,
        'details': details
    }


def format_results(results: Dict, filename: str) -> str:
    """格式化结果为字符串"""
    output = []
    output.append("=" * 60)
    output.append("F1-Score评估结果（项级匹配，容忍款次差异）")
    output.append("=" * 60)
    output.append(f"文件: {filename}")
    output.append(f"总样本数: {results['total_samples']}")
    output.append(f"有效样本数: {results['valid_samples']}")
    output.append(f"跳过样本数: {results['skipped_samples']}")
    output.append("-" * 60)
    output.append(f"True Positive (匹配项): {results['true_positive']}")
    output.append(f"False Positive (多余项): {results['false_positive']}")
    output.append(f"False Negative (遗漏项): {results['false_negative']}")
    output.append("-" * 60)
    output.append(f"Precision: {results['precision']:.2f}%")
    output.append(f"Recall: {results['recall']:.2f}%")
    output.append(f"F1-Score: {results['f1_score']:.2f}%")
    output.append("=" * 60)

    return "\n".join(output)


def format_error_details(results: Dict) -> str:
    """格式化错误详情"""
    output = []
    output.append("\n" + "-" * 60)
    output.append("错误样本详情（部分匹配样本视为错误，仅完全匹配为正确）")
    output.append("-" * 60)

    error_count = 0
    for detail in results['details']:
        if not detail['correct'] and not detail['skipped']:
            error_count += 1
            output.append(f"\n样本 #{detail['index']}:")
            output.append(f"  标准答案: {detail['ground_truth']}")
            output.append(f"  模型回答: {detail['prediction']}")
            output.append(f"  匹配项数/总GT项: {detail['tp']}/{len(detail['gt_items'])}")
            output.append(f"  多余项: {detail['fp']}, 遗漏项: {detail['fn']}")
            if detail['gt_items']:
                output.append(f"  GT项: {', '.join(detail['gt_items'])}")
            if detail['pred_items']:
                output.append(f"  Pred项: {', '.join(detail['pred_items'])}")

    if error_count == 0:
        output.append("\n没有错误样本！")
    else:
        output.append(f"\n共 {error_count} 个错误样本")

    output.append("-" * 60)

    return "\n".join(output)


def append_to_log(log_file: Path, content: str, error_details: str, filename: str):
    """追加内容到日志文件"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    separator = "\n\n" + "█" * 80 + "\n"
    separator += f"█ 评估时间: {timestamp}\n"
    separator += f"█ 评估文件: {filename}\n"
    separator += "█" * 80 + "\n\n"

    # 如果文件存在，追加内容；否则创建新文件
    mode = 'a' if log_file.exists() else 'w'

    with open(log_file, mode, encoding='utf-8') as f:
        if mode == 'a':
            f.write(separator)
        f.write(content)
        f.write(error_details)
        f.write("\n")


def append_to_csv(csv_file: Path, results: Dict, filename: str):
    """追加结果到CSV文件"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # CSV表头
    headers = [
        '评估时间',
        '文件名',
        '总样本数',
        '有效样本数',
        '跳过样本数',
        'True Positive',
        'False Positive',
        'False Negative',
        'Precision (%)',
        'Recall (%)',
        'F1-Score (%)'
    ]

    # 数据行
    row = [
        timestamp,
        filename,
        results['total_samples'],
        results['valid_samples'],
        results['skipped_samples'],
        results['true_positive'],
        results['false_positive'],
        results['false_negative'],
        f"{results['precision']:.2f}",
        f"{results['recall']:.2f}",
        f"{results['f1_score']:.2f}"
    ]

    # 检查文件是否存在
    file_exists = csv_file.exists()

    # 写入CSV
    with open(csv_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        if not file_exists:
            # 如果文件不存在，写入表头
            writer.writerow(headers)

        # 写入数据行
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='计算F1-Score（条文列表匹配）')
    parser.add_argument('--input_dir', type=str, required=True, help='输入文件夹路径')
    parser.add_argument('--filename', type=str, default='pre-U-1.jsonl', help='要评估的文件名')
    parser.add_argument('--log_filename', type=str, default='evaluation.log', help='日志文件名')
    parser.add_argument('--show_errors', action='store_true', help='是否在控制台显示错误详情')

    args = parser.parse_args()

    # 构建完整文件路径
    input_file = Path(args.input_dir) / args.filename
    log_file = Path(args.input_dir) / args.log_filename

    # 生成CSV文件名（与log文件同名，扩展名改为.csv）
    csv_file = log_file.with_suffix('.csv')

    if not input_file.exists():
        print(f"错误: 文件不存在 - {input_file}")
        return

    print(f"读取文件: {input_file}")

    # 读取数据
    data = read_jsonl(str(input_file))
    print(f"共读取 {len(data)} 条数据\n")

    # 提取ground_truth和model_response
    ground_truths = []
    predictions = []

    for item in data:
        ground_truths.append(item.get('ground_truth', ''))
        # 删除model_response中的句号
        predictions.append(item.get('model_response', '').replace('。', ''))

    # 计算F1-Score
    print("正在计算F1-Score...\n")
    results = calculate_f1_score(ground_truths, predictions)

    # 格式化结果
    formatted_results = format_results(results, args.filename)
    error_details = format_error_details(results)

    # 输出到控制台
    print(formatted_results)

    # 如果指定了显示错误详情，输出到控制台
    if args.show_errors:
        print(error_details)

    # 追加到日志文件
    append_to_log(log_file, formatted_results, error_details, args.filename)
    print(f"\n结果已追加到日志文件: {log_file}")

    # 追加到CSV文件
    append_to_csv(csv_file, results, args.filename)
    print(f"结果已追加到CSV文件: {csv_file}")


if __name__ == "__main__":
    main()