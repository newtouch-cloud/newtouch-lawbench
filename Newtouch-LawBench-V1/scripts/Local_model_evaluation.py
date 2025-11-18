import json
import requests
from typing import List, Dict
import argparse
import time
import sys
import os
from pathlib import Path


def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def call_vllm_api(question: str, api_url: str, timeout: int = 60, max_retries: int = 3, retry_delay: float = 2.0) -> str:
    """调用vLLM部署的模型API，支持重试"""
    headers = {
        "Content-Type": "application/json"
    }
    
    payload = {
        "messages": [
            {"role": "user", "content": question}
        ],
        "temperature": 0.1,
        "max_tokens": 1024
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(api_url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            return result['choices'][0]['message']['content']
        except requests.exceptions.HTTPError as e:
            print(f"HTTP错误 (尝试 {attempt + 1}/{max_retries}): {e}", flush=True)
            # 打印详细错误信息
            try:
                error_detail = response.json()
                print(f"错误详情: {error_detail}", flush=True)
            except:
                print(f"响应状态码: {response.status_code}", flush=True)
                print(f"响应内容: {response.text[:200]}", flush=True)
            
            # 如果还有重试次数，等待后重试
            if attempt < max_retries - 1:
                print(f"等待 {retry_delay} 秒后重试...", flush=True)
                time.sleep(retry_delay)
            else:
                print("达到最大重试次数，跳过此请求", flush=True)
                return ""
        except requests.exceptions.Timeout:
            print(f"请求超时 (尝试 {attempt + 1}/{max_retries})", flush=True)
            if attempt < max_retries - 1:
                print(f"等待 {retry_delay} 秒后重试...", flush=True)
                time.sleep(retry_delay)
            else:
                print("达到最大重试次数，跳过此请求", flush=True)
                return ""
        except Exception as e:
            print(f"API调用失败 (尝试 {attempt + 1}/{max_retries}): {type(e).__name__}: {e}", flush=True)
            if attempt < max_retries - 1:
                print(f"等待 {retry_delay} 秒后重试...", flush=True)
                time.sleep(retry_delay)
            else:
                print("达到最大重试次数，跳过此请求", flush=True)
                return ""
    
    return ""


def save_results(results: List[Dict], output_file: str):
    """保存结果到JSONL文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')


def get_jsonl_files(input_dir: str) -> List[str]:
    """获取文件夹中所有的JSONL文件"""
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    
    jsonl_files = list(input_path.glob("*.jsonl"))
    return sorted([str(f) for f in jsonl_files])


def generate_output_filename(input_filename: str) -> str:
    """生成输出文件名: pre-原始文件名(去除-test等后缀)"""
    # 获取不带扩展名的文件名
    name_without_ext = Path(input_filename).stem
    
    # 如果文件名以 -test, -train, -dev, -val 等结尾，去掉这些后缀
    suffixes_to_remove = ['-test', '-train', '-dev', '-val', '-valid', '-validation']
    for suffix in suffixes_to_remove:
        if name_without_ext.endswith(suffix):
            name_without_ext = name_without_ext[:-len(suffix)]
            break
    
    # 添加 pre- 前缀并保持 .jsonl 扩展名
    return f"pre-{name_without_ext}.jsonl"


def process_single_file(input_file: str, output_file: str, args):
    """处理单个JSONL文件"""
    print(f"\n{'#'*60}", flush=True)
    print(f"开始处理文件: {input_file}", flush=True)
    print(f"输出文件: {output_file}", flush=True)
    print(f"{'#'*60}\n", flush=True)
    
    # 读取数据
    print(f"读取文件: {input_file}", flush=True)
    data = read_jsonl(input_file)
    print(f"共读取 {len(data)} 条数据", flush=True)
    
    # 处理每条数据
    results = []
    success_count = 0
    fail_count = 0
    
    for idx, item in enumerate(data):
        question = item['question']
        ground_truth = item['answer']
        
        print(f"\n处理第 {idx + 1}/{len(data)} 条数据...", flush=True)
        
        # 调用模型
        start_time = time.time()
        model_response = call_vllm_api(
            question, 
            args.api_url,
            timeout=args.timeout,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay
        )
        elapsed = time.time() - start_time
        
        # 统计成功/失败
        if model_response:
            success_count += 1
            print(f"✅ 调用成功 (耗时: {elapsed:.2f}秒)", flush=True)
        else:
            fail_count += 1
            print(f"❌ 调用失败 (耗时: {elapsed:.2f}秒)", flush=True)
        
        # 保存结果
        result = {
            "question": question,
            "ground_truth": ground_truth,
            "model_response": model_response
        }
        results.append(result)
        
        # 每10条显示一次进度
        if (idx + 1) % 10 == 0 or idx == 0:
            print(f"进度: {idx + 1}/{len(data)}, 成功={success_count}, 失败={fail_count}", flush=True)
        
        # 请求间隔，避免过载
        if idx < len(data) - 1:
            time.sleep(args.request_interval)
    
    # 保存最终结果
    save_results(results, output_file)
    
    # 统计信息
    print(f"\n{'='*60}", flush=True)
    print(f"文件处理完成: {os.path.basename(input_file)}", flush=True)
    print(f"结果已保存到: {output_file}", flush=True)
    print(f"总数据量: {len(data)} 条", flush=True)
    print(f"成功: {success_count} 条 ({success_count/len(data)*100:.1f}%)", flush=True)
    print(f"失败: {fail_count} 条 ({fail_count/len(data)*100:.1f}%)", flush=True)
    print(f"{'='*60}\n", flush=True)
    
    return len(data), success_count, fail_count


def main():
    parser = argparse.ArgumentParser(description='批量评测法律问答模型')
    parser.add_argument('--input_dir', type=str, required=True, help='输入JSONL文件夹路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出JSONL文件夹路径')
    parser.add_argument('--api_url', type=str, default='http://localhost:8020/v1/chat/completions', 
                        help='vLLM API地址')
    parser.add_argument('--max_retries', type=int, default=3, help='API调用最大重试次数')
    parser.add_argument('--retry_delay', type=float, default=1.0, help='重试延迟(秒)')
    parser.add_argument('--request_interval', type=float, default=0.1, help='每次请求间隔(秒)')
    parser.add_argument('--timeout', type=int, default=60, help='单次请求超时时间(秒)')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {args.output_dir}", flush=True)
    
    # 获取所有JSONL文件
    try:
        jsonl_files = get_jsonl_files(args.input_dir)
    except FileNotFoundError as e:
        print(f"错误: {e}", flush=True)
        return
    
    if not jsonl_files:
        print(f"警告: 在 {args.input_dir} 中没有找到任何JSONL文件", flush=True)
        return
    
    print(f"找到 {len(jsonl_files)} 个JSONL文件", flush=True)
    print(f"配置: 最大重试={args.max_retries}, 重试延迟={args.retry_delay}秒, 请求间隔={args.request_interval}秒, 超时={args.timeout}秒\n", flush=True)
    
    # 处理每个文件
    total_files = len(jsonl_files)
    total_data_count = 0
    total_success_count = 0
    total_fail_count = 0
    
    for file_idx, input_file in enumerate(jsonl_files, 1):
        # 生成输出文件名: pre-原始文件名(去除-test等后缀)
        input_filename = os.path.basename(input_file)
        output_filename = generate_output_filename(input_filename)
        output_file = os.path.join(args.output_dir, output_filename)
        
        print(f"\n{'*'*60}", flush=True)
        print(f"进度: [{file_idx}/{total_files}]", flush=True)
        print(f"输入文件: {input_filename}", flush=True)
        print(f"输出文件: {output_filename}", flush=True)
        print(f"{'*'*60}", flush=True)
        
        try:
            data_count, success_count, fail_count = process_single_file(input_file, output_file, args)
            total_data_count += data_count
            total_success_count += success_count
            total_fail_count += fail_count
        except Exception as e:
            print(f"处理文件 {input_filename} 时出错: {e}", flush=True)
            continue
    
    # 最终统计
    print(f"\n{'#'*60}", flush=True)
    print(f"所有文件处理完成!", flush=True)
    print(f"{'#'*60}", flush=True)
    print(f"处理文件数: {total_files}", flush=True)
    print(f"总数据量: {total_data_count} 条", flush=True)
    print(f"总成功: {total_success_count} 条 ({total_success_count/total_data_count*100:.1f}%)" if total_data_count > 0 else "总成功: 0 条", flush=True)
    print(f"总失败: {total_fail_count} 条 ({total_fail_count/total_data_count*100:.1f}%)" if total_data_count > 0 else "总失败: 0 条", flush=True)
    print(f"结果保存在: {args.output_dir}", flush=True)
    print(f"{'#'*60}", flush=True)


if __name__ == "__main__":
    main()