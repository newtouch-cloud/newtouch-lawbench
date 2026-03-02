import json
import os
import argparse  # 引入参数解析库
from rouge_chinese import Rouge

from bert_score import score as bertscore

def calculate_rouge_l(file_path):
    """
    读取 JSONL 文件并计算基于字的 ROUGE-L 平均分
    """
    
    # 检查文件是否存在
    if not os.path.exists(file_path):
        print(f"❌ 错误: 找不到文件 '{file_path}'")
        return

    preds = []  # 模型生成的预测 (Hypothesis)
    refs = []   # 标准答案 (Reference)

    print(f"📂 正在读取文件: {file_path} ...")
    
    count = 0
    skipped = 0
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    line = line.strip()
                    if not line: continue
                    
                    data = json.loads(line)
                    
                    ground_truth = data.get('ground_truth', '')
                    model_response = data.get('model_response', '')

                    # =======================================================
                    # 关键步骤：强制转换为“字级别” (Character-level)
                    # =======================================================
                    gt_spaced = ' '.join(list(ground_truth))
                    pred_spaced = ' '.join(list(model_response))

                    # 防止空数据报错
                    if gt_spaced.strip() and pred_spaced.strip():
                        refs.append(gt_spaced)
                        preds.append(pred_spaced)
                        count += 1
                    else:
                        skipped += 1
                        # 只有调试时才打印跳过信息，避免刷屏
                        # print(f"警告: 第 {line_num} 行数据内容为空，已跳过。")
                        
                except json.JSONDecodeError:
                    print(f"⚠️ 警告: 第 {line_num} 行 JSON 格式错误，已跳过。")
                    skipped += 1
    except Exception as e:
        print(f"❌ 读取文件出错: {e}")
        return

    if count == 0:
        print("❌ 错误: 没有提取到有效的测试数据。")
        return

    print(f"✅ 成功加载 {count} 条数据 (跳过 {skipped} 条)，正在计算 ROUGE-L ...")

    # 初始化 ROUGE 计算器
    rouge = Rouge()
    
    # avg=True 会直接返回所有数据的平均分
    try:
        scores = rouge.get_scores(preds, refs, avg=True)
        
        # 提取 ROUGE-L 的 F1 分数
        rouge_l_f1 = scores['rouge-l']['f']
        rouge_l_precision = scores['rouge-l']['p']
        rouge_l_recall = scores['rouge-l']['r']

        print("\n" + "=" * 40)
        print(f"📊 评估结果 (ROUGE-L Character-Level)")
        print("=" * 40)
        print(f"👉 F1 Score (综合得分): {rouge_l_f1:.4f}")
        print(f"   Precision (查准率):  {rouge_l_precision:.4f}")
        print(f"   Recall    (查全率):  {rouge_l_recall:.4f}")
        print("=" * 40 + "\n")
        
    except Exception as e:
        print(f"❌ 计算过程出错: {e}")

if __name__ == "__main__":
    # 定义命令行参数
    parser = argparse.ArgumentParser(description='计算法律大模型 ROUGE-L (字级别) 评分')
    
    # 添加 'file' 参数
    # parser.add_argument('file', type=str, help='输入的 JSONL 数据文件路径')
    parser.add_argument('--input_dir', type=str, required=True, help='输入文件夹路径')
    
    # 解析参数
    args = parser.parse_args()
    
    # 执行计算
    # calculate_rouge_l(args.file)
    calculate_rouge_l(args.input_dir)