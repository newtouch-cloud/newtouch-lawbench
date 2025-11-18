import json
import argparse
import csv
from pathlib import Path
from typing import List, Dict
from datetime import datetime


def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def calculate_accuracy(ground_truths: List[str], predictions: List[str]) -> Dict:
    """计算准确度"""
    total_samples = len(ground_truths)
    correct_count = 0
    skipped_count = 0
    
    # 详细记录
    details = []
    
    for idx, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        # 清理空格、删除分号并转大写
        gt_clean = gt.strip().replace('；', '').replace(';', '').upper()
        pred_clean = pred.strip().replace('；', '').replace(';', '').upper()
        
        if not gt_clean or not pred_clean:
            skipped_count += 1
            details.append({
                'index': idx + 1,
                'ground_truth': gt,
                'prediction': pred,
                'correct': False,
                'skipped': True
            })
        else:
            is_correct = (gt_clean == pred_clean)
            if is_correct:
                correct_count += 1
            details.append({
                'index': idx + 1,
                'ground_truth': gt_clean,
                'prediction': pred_clean,
                'correct': is_correct,
                'skipped': False
            })
    
    valid_samples = total_samples - skipped_count
    accuracy = (correct_count / valid_samples * 100) if valid_samples > 0 else 0.0
    
    return {
        'total_samples': total_samples,
        'valid_samples': valid_samples,
        'skipped_samples': skipped_count,
        'correct_count': correct_count,
        'incorrect_count': valid_samples - correct_count,
        'accuracy': accuracy,
        'details': details
    }


def format_results(results: Dict, filename: str) -> str:
    """格式化结果为字符串"""
    output = []
    output.append("=" * 60)
    output.append("准确度评估结果")
    output.append("=" * 60)
    output.append(f"文件: {filename}")
    output.append(f"总样本数: {results['total_samples']}")
    output.append(f"有效样本数: {results['valid_samples']}")
    output.append(f"跳过样本数: {results['skipped_samples']}")
    output.append("-" * 60)
    output.append(f"正确数量: {results['correct_count']}")
    output.append(f"错误数量: {results['incorrect_count']}")
    output.append(f"准确度: {results['accuracy']:.2f}%")
    output.append("=" * 60)
    
    return "\n".join(output)


def format_error_details(results: Dict) -> str:
    """格式化错误详情"""
    output = []
    output.append("\n" + "-" * 60)
    output.append("错误样本详情")
    output.append("-" * 60)
    
    error_count = 0
    for detail in results['details']:
        if not detail['correct'] and not detail['skipped']:
            error_count += 1
            output.append(f"\n样本 #{detail['index']}:")
            output.append(f"  标准答案: {detail['ground_truth']}")
            output.append(f"  模型回答: {detail['prediction']}")
    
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
        '正确数量',
        '错误数量',
        '准确度 (%)'
    ]
    
    # 数据行
    row = [
        timestamp,
        filename,
        results['total_samples'],
        results['valid_samples'],
        results['skipped_samples'],
        results['correct_count'],
        results['incorrect_count'],
        f"{results['accuracy']:.2f}"
    ]
    
    # 检查文件是否存在
    file_exists = csv_file.exists()
    
    # 写入CSV
    with open(csv_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        if file_exists:
            # 如果文件已存在，先写入表头行（作为分隔）
            writer.writerow(headers)
        else:
            # 如果文件不存在，写入表头
            writer.writerow(headers)
        
        # 写入数据行
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='计算准确度')
    parser.add_argument('--input_dir', type=str, required=True, help='输入文件夹路径')
    parser.add_argument('--filename', type=str, default='pre-A-3.jsonl', help='要评估的文件名')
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
        # 删除model_response中的&符号
        predictions.append(item.get('model_response', '').replace('&', ''))
    
    # 计算准确度
    print("正在计算准确度...\n")
    results = calculate_accuracy(ground_truths, predictions)
    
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