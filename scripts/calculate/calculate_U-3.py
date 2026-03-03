import json
import argparse
import csv
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import re
import unicodedata
from difflib import SequenceMatcher


def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def normalize_text(text: str) -> str:
    """标准化文本：NFKC规范化、移除标点、统一全半角"""
    if not text:
        return ''
    # NFKC + 移除标点/空格
    text = unicodedata.normalize('NFKC', text).strip()
    text = re.sub(r'[；;，,。.!？]', '', text)  # 统一标点
    text = text.replace('：', ':').replace('（', '(').replace('）', ')')  # 半角
    return text


def fuzzy_match(a: str, b: str, threshold: float = 0.8) -> bool:
    """模糊匹配：基于编辑距离"""
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= threshold


def extract_fields(text: str) -> Dict[str, str]:
    """从文本中提取所犯罪名、文书类型、被告人姓名、被告人性别、文化程度"""
    result = {
        'crime': '',
        'doc_type': '',
        'defendant_name': '',
        'defendant_gender': '',
        'education': ''
    }
    
    # 清理文本：移除换行符和多余空格
    text = text.replace('\n', '').replace('\r', '')
    
    # 提取所犯罪名（处理多匹配，取首个非空）
    crime_pattern = r'所犯罪名[：:](.*?)(?:[；;]|$)'
    crime_matches = re.findall(crime_pattern, text)
    if crime_matches:
        result['crime'] = normalize_text(crime_matches[0])
    
    # 提取文书类型（处理多匹配，取首个非空）
    doc_type_pattern = r'文书类型[：:](.*?)(?:[；;]|$)'
    doc_type_matches = re.findall(doc_type_pattern, text)
    if doc_type_matches:
        result['doc_type'] = normalize_text(doc_type_matches[0])
    
    # 提取被告人姓名（处理多匹配，取首个非空）
    defendant_name_pattern = r'被告人姓名[：:](.*?)(?:[；;]|$)'
    defendant_name_matches = re.findall(defendant_name_pattern, text)
    if defendant_name_matches:
        result['defendant_name'] = normalize_text(defendant_name_matches[0])
    
    # 提取被告人性别（处理多匹配，取首个非空）
    defendant_gender_pattern = r'被告人性别[：:](.*?)(?:[；;]|$)'
    defendant_gender_matches = re.findall(defendant_gender_pattern, text)
    if defendant_gender_matches:
        result['defendant_gender'] = normalize_text(defendant_gender_matches[0])
    
    # 提取文化程度（处理多匹配，取首个非空）
    education_pattern = r'文化程度[：:](.*?)(?:[；;。]|$)'
    education_matches = re.findall(education_pattern, text)
    if education_matches:
        result['education'] = normalize_text(education_matches[0])
    
    return result


def normalize_education(text: str) -> str:
    """标准化文化程度（去除"文化"后缀，并映射常见变体）"""
    if not text:
        return text
    # 移除"文化"后缀
    text = text.replace('文化', '').strip()
    # 扩展映射变体
    edu_map = {
        '小学': '小学',
        '初中': '初中',
        '高中': '高中',
        '大学': '大学',
        '文盲': '无',
        '无': '无'
    }
    return edu_map.get(text, text)


def calculate_field_metrics(gt_value: str, pred_value: str, field_name: str = '') -> Tuple[int, int, int]:
    """计算单个字段的TP、FP、FN"""
    gt_clean = normalize_text(gt_value)
    pred_clean = normalize_text(pred_value)
    
    # 特殊处理文化程度字段
    if field_name == 'education':
        gt_clean = normalize_education(gt_clean)
        pred_clean = normalize_education(pred_clean)
    
    # 特殊处理被告人性别
    if field_name == 'defendant_gender':
        gt_clean = '男' if '男' in gt_clean else ('女' if '女' in gt_clean else gt_clean)
        pred_clean = '男' if '男' in pred_clean or '男性' in pred_clean else ('女' if '女' in pred_clean or '女性' in pred_clean else pred_clean)
    
    # 如果都为空或都是"未提及"，不计入统计
    if (not gt_clean or gt_clean == "未提及") and (not pred_clean or pred_clean == "未提及"):
        return 0, 0, 0
    
    # 字段特定匹配规则
    match = False
    if field_name in ['defendant_name']:
        match = fuzzy_match(gt_clean, pred_clean, threshold=0.85)  # 姓名阈值稍低，容忍部分匹配
    elif field_name in ['crime', 'doc_type']:
        match = fuzzy_match(gt_clean, pred_clean, threshold=0.9)  # 罪名/文书阈值高
    elif field_name == 'education':
        # 文化程度使用关键字包含匹配
        match = gt_clean in pred_clean or fuzzy_match(gt_clean, pred_clean, 0.8)
    else:
        match = (gt_clean == pred_clean)  # 其他字段精确匹配（性别已标准化）
    
    if match and gt_clean:
        return 1, 0, 0  # TP=1, FP=0, FN=0
    
    # 如果ground_truth有值但预测错误或为空
    if gt_clean and gt_clean != "未提及":
        if not pred_clean or pred_clean == "未提及":
            return 0, 0, 1  # TP=0, FP=0, FN=1 (漏报)
        else:
            return 0, 1, 1  # TP=0, FP=1, FN=1 (预测错误)
    
    # 如果ground_truth为空但预测有值
    if (not gt_clean or gt_clean == "未提及") and pred_clean and pred_clean != "未提及":
        return 0, 1, 0  # TP=0, FP=1, FN=0 (误报)
    
    return 0, 0, 0


def calculate_f1_score(ground_truths: List[str], predictions: List[str]) -> Dict:
    """计算F1-Score"""
    total_samples = len(ground_truths)
    skipped_count = 0
    
    # 五个字段的统计
    metrics = {
        'crime': {'tp': 0, 'fp': 0, 'fn': 0},
        'doc_type': {'tp': 0, 'fp': 0, 'fn': 0},
        'defendant_name': {'tp': 0, 'fp': 0, 'fn': 0},
        'defendant_gender': {'tp': 0, 'fp': 0, 'fn': 0},
        'education': {'tp': 0, 'fp': 0, 'fn': 0}
    }
    
    # 详细记录
    details = []
    
    for idx, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        if not gt.strip() or not pred.strip():
            skipped_count += 1
            details.append({
                'index': idx + 1,
                'ground_truth': gt,
                'prediction': pred,
                'skipped': True,
                'crime_match': False,
                'doc_type_match': False,
                'defendant_name_match': False,
                'defendant_gender_match': False,
                'education_match': False
            })
            continue
        
        # 提取字段（已内置normalize）
        gt_fields = extract_fields(gt)
        pred_fields = extract_fields(pred)
        
        # 计算每个字段的指标
        crime_tp, crime_fp, crime_fn = calculate_field_metrics(
            gt_fields['crime'], pred_fields['crime'], 'crime'
        )
        doc_type_tp, doc_type_fp, doc_type_fn = calculate_field_metrics(
            gt_fields['doc_type'], pred_fields['doc_type'], 'doc_type'
        )
        defendant_name_tp, defendant_name_fp, defendant_name_fn = calculate_field_metrics(
            gt_fields['defendant_name'], pred_fields['defendant_name'], 'defendant_name'
        )
        defendant_gender_tp, defendant_gender_fp, defendant_gender_fn = calculate_field_metrics(
            gt_fields['defendant_gender'], pred_fields['defendant_gender'], 'defendant_gender'
        )
        education_tp, education_fp, education_fn = calculate_field_metrics(
            gt_fields['education'], pred_fields['education'], 'education'
        )
        
        # 累加统计
        metrics['crime']['tp'] += crime_tp
        metrics['crime']['fp'] += crime_fp
        metrics['crime']['fn'] += crime_fn
        
        metrics['doc_type']['tp'] += doc_type_tp
        metrics['doc_type']['fp'] += doc_type_fp
        metrics['doc_type']['fn'] += doc_type_fn
        
        metrics['defendant_name']['tp'] += defendant_name_tp
        metrics['defendant_name']['fp'] += defendant_name_fp
        metrics['defendant_name']['fn'] += defendant_name_fn
        
        metrics['defendant_gender']['tp'] += defendant_gender_tp
        metrics['defendant_gender']['fp'] += defendant_gender_fp
        metrics['defendant_gender']['fn'] += defendant_gender_fn
        
        metrics['education']['tp'] += education_tp
        metrics['education']['fp'] += education_fp
        metrics['education']['fn'] += education_fn
        
        # 记录详情
        details.append({
            'index': idx + 1,
            'ground_truth': gt,
            'prediction': pred,
            'skipped': False,
            'gt_fields': gt_fields,
            'pred_fields': pred_fields,
            'crime_match': crime_tp == 1,
            'doc_type_match': doc_type_tp == 1,
            'defendant_name_match': defendant_name_tp == 1,
            'defendant_gender_match': defendant_gender_tp == 1,
            'education_match': education_tp == 1
        })
    
    valid_samples = total_samples - skipped_count
    
    # 计算总体的TP、FP、FN
    total_tp = sum(m['tp'] for m in metrics.values())
    total_fp = sum(m['fp'] for m in metrics.values())
    total_fn = sum(m['fn'] for m in metrics.values())
    
    # 计算Precision、Recall、F1-Score
    precision = (total_tp / (total_tp + total_fp)) if (total_tp + total_fp) > 0 else 0.0
    recall = (total_tp / (total_tp + total_fn)) if (total_tp + total_fn) > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    
    # 计算每个字段的F1-Score
    field_scores = {}
    for field, m in metrics.items():
        field_precision = (m['tp'] / (m['tp'] + m['fp'])) if (m['tp'] + m['fp']) > 0 else 0.0
        field_recall = (m['tp'] / (m['tp'] + m['fn'])) if (m['tp'] + m['fn']) > 0 else 0.0
        field_f1 = (2 * field_precision * field_recall / (field_precision + field_recall)) if (field_precision + field_recall) > 0 else 0.0
        field_scores[field] = {
            'precision': field_precision * 100,
            'recall': field_recall * 100,
            'f1_score': field_f1 * 100,
            'tp': m['tp'],
            'fp': m['fp'],
            'fn': m['fn']
        }
    
    return {
        'total_samples': total_samples,
        'valid_samples': valid_samples,
        'skipped_samples': skipped_count,
        'total_tp': total_tp,
        'total_fp': total_fp,
        'total_fn': total_fn,
        'precision': precision * 100,
        'recall': recall * 100,
        'f1_score': f1_score * 100,
        'field_scores': field_scores,
        'details': details
    }


def format_results(results: Dict, filename: str) -> str:
    """格式化结果为字符串"""
    output = []
    output.append("=" * 60)
    output.append("F1-Score评估结果")
    output.append("=" * 60)
    output.append(f"文件: {filename}")
    output.append(f"总样本数: {results['total_samples']}")
    output.append(f"有效样本数: {results['valid_samples']}")
    output.append(f"跳过样本数: {results['skipped_samples']}")
    output.append("-" * 60)
    output.append("总体指标:")
    output.append(f"  True Positive: {results['total_tp']}")
    output.append(f"  False Positive: {results['total_fp']}")
    output.append(f"  False Negative: {results['total_fn']}")
    output.append(f"  Precision: {results['precision']:.2f}%")
    output.append(f"  Recall: {results['recall']:.2f}%")
    output.append(f"  F1-Score: {results['f1_score']:.2f}%")
    output.append("-" * 60)
    output.append("各字段指标:")
    
    field_names = {
        'crime': '所犯罪名',
        'doc_type': '文书类型',
        'defendant_name': '被告人姓名',
        'defendant_gender': '被告人性别',
        'education': '文化程度'
    }
    
    for field, scores in results['field_scores'].items():
        output.append(f"\n  {field_names[field]}:")
        output.append(f"    TP: {scores['tp']}, FP: {scores['fp']}, FN: {scores['fn']}")
        output.append(f"    Precision: {scores['precision']:.2f}%")
        output.append(f"    Recall: {scores['recall']:.2f}%")
        output.append(f"    F1-Score: {scores['f1_score']:.2f}%")
    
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
        if detail['skipped']:
            continue
        
        # 检查是否有任何字段不匹配
        if not (detail['crime_match'] and detail['doc_type_match'] and 
                detail['defendant_name_match'] and detail['defendant_gender_match'] and 
                detail['education_match']):
            error_count += 1
            output.append(f"\n样本 #{detail['index']}:")
            output.append(f"  标准答案: {detail['ground_truth']}")
            output.append(f"  模型回答: {detail['prediction']}")
            output.append(f"  字段匹配情况:")
            output.append(f"    所犯罪名: {'✓' if detail['crime_match'] else '✗'} (标准: {detail['gt_fields']['crime']} | 预测: {detail['pred_fields']['crime']})")
            output.append(f"    文书类型: {'✓' if detail['doc_type_match'] else '✗'} (标准: {detail['gt_fields']['doc_type']} | 预测: {detail['pred_fields']['doc_type']})")
            output.append(f"    被告人姓名: {'✓' if detail['defendant_name_match'] else '✗'} (标准: {detail['gt_fields']['defendant_name']} | 预测: {detail['pred_fields']['defendant_name']})")
            output.append(f"    被告人性别: {'✓' if detail['defendant_gender_match'] else '✗'} (标准: {detail['gt_fields']['defendant_gender']} | 预测: {detail['pred_fields']['defendant_gender']})")
            output.append(f"    文化程度: {'✓' if detail['education_match'] else '✗'} (标准: {detail['gt_fields']['education']} | 预测: {detail['pred_fields']['education']})")
    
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
        'Total TP',
        'Total FP',
        'Total FN',
        'Precision (%)',
        'Recall (%)',
        'F1-Score (%)',
        '所犯罪名 F1 (%)',
        '文书类型 F1 (%)',
        '被告人姓名 F1 (%)',
        '被告人性别 F1 (%)',
        '文化程度 F1 (%)'
    ]
    
    # 数据行
    row = [
        timestamp,
        filename,
        results['total_samples'],
        results['valid_samples'],
        results['skipped_samples'],
        results['total_tp'],
        results['total_fp'],
        results['total_fn'],
        f"{results['precision']:.2f}",
        f"{results['recall']:.2f}",
        f"{results['f1_score']:.2f}",
        f"{results['field_scores']['crime']['f1_score']:.2f}",
        f"{results['field_scores']['doc_type']['f1_score']:.2f}",
        f"{results['field_scores']['defendant_name']['f1_score']:.2f}",
        f"{results['field_scores']['defendant_gender']['f1_score']:.2f}",
        f"{results['field_scores']['education']['f1_score']:.2f}"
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
    parser = argparse.ArgumentParser(description='计算F1-Score')
    parser.add_argument('--input_dir', type=str, required=True, help='输入文件夹路径')
    parser.add_argument('--filename', type=str, default='pre-U-3.jsonl', help='要评估的文件名')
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
        predictions.append(item.get('model_response', ''))
    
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