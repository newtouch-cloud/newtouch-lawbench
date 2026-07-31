import json
from openai import OpenAI
from typing import List, Dict
import argparse
import time
import signal
import sys
import os
from pathlib import Path





def _safe_extract_openai_obj_content(resp_obj):
    """
    兼容 OpenAI SDK 对象 / dict 返回。
    目的：避免 choices[0] 报 IndexError 时只看到 list index out of range，
    而是打印出真实响应结构。
    """
    # dict 格式
    if isinstance(resp_obj, dict):
        if resp_obj.get("error"):
            raise RuntimeError(f"API返回error: {resp_obj.get('error')}; 完整返回前2000字符={repr(resp_obj)[:2000]}")
        choices = resp_obj.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            raise RuntimeError(f"API返回choices为空或不存在; 完整返回前2000字符={repr(resp_obj)[:2000]}")
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and msg.get("content") is not None:
                return str(msg.get("content"))
            if first.get("text") is not None:
                return str(first.get("text"))
        raise RuntimeError(f"choices[0]结构异常; choices[0]={repr(first)[:2000]}")

    # OpenAI SDK / pydantic object 格式
    choices = getattr(resp_obj, "choices", None)
    if choices is None:
        raise RuntimeError(f"API响应对象没有choices字段; 类型={type(resp_obj)}; 内容前2000字符={repr(resp_obj)[:2000]}")

    try:
        n = len(choices)
    except Exception:
        n = None

    if n == 0:
        raise RuntimeError(f"API响应choices为空; 类型={type(resp_obj)}; 内容前2000字符={repr(resp_obj)[:2000]}")

    try:
        first = choices[0]
    except Exception as e:
        raise RuntimeError(f"读取choices[0]失败: {type(e).__name__}: {e}; choices={repr(choices)[:2000]}")

    msg = getattr(first, "message", None)
    if msg is not None:
        content = getattr(msg, "content", None)
        if content is not None:
            return str(content)

        # 有些模型把内容放 reasoning_content，兜底读一下
        reasoning_content = getattr(msg, "reasoning_content", None)
        if reasoning_content is not None:
            return str(reasoning_content)

    text = getattr(first, "text", None)
    if text is not None:
        return str(text)

    raise RuntimeError(
        f"choices[0]里没有 message.content / reasoning_content / text; "
        f"choices[0]={repr(first)[:2000]}; 完整响应前2000字符={repr(resp_obj)[:2000]}"
    )

def _safe_extract_api_content(response):
    """
    从 OpenAI-compatible response 中安全提取 content。
    如果返回异常，抛出带原始响应的 RuntimeError，避免只看到 IndexError。
    """
    try:
        status_code = getattr(response, "status_code", None)
        text = getattr(response, "text", "")
        data = response.json()
    except Exception as e:
        raise RuntimeError(f"API响应不是合法JSON: {type(e).__name__}: {e}; 原始响应前2000字符={repr(getattr(response, 'text', '')[:2000])}")

    if isinstance(data, dict) and data.get("error"):
        raise RuntimeError(f"API返回error: {data.get('error')}; HTTP状态={status_code}; 原始响应前2000字符={repr(text[:2000])}")

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or len(choices) == 0:
        raise RuntimeError(f"API返回choices为空或不存在; HTTP状态={status_code}; 原始响应前2000字符={repr(text[:2000])}")

    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError(f"choices[0]不是dict: {repr(first)[:1000]}; 原始响应前2000字符={repr(text[:2000])}")

    message = first.get("message")
    if isinstance(message, dict) and message.get("content") is not None:
        return str(message.get("content"))

    if first.get("text") is not None:
        return str(first.get("text"))

    raise RuntimeError(f"choices[0]里没有message.content或text; choices[0]={repr(first)[:2000]}; 原始响应前2000字符={repr(text[:2000])}")

def extract_openai_content_or_raise(resp_json):
    """
    兼容 OpenAI-compatible 返回格式，并在 choices 为空时抛出可读错误。
    """
    if not isinstance(resp_json, dict):
        raise RuntimeError(f"API返回不是JSON对象: {repr(resp_json)[:1000]}")

    if "error" in resp_json:
        raise RuntimeError(f"API返回error: {resp_json.get('error')}")

    choices = resp_json.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        raise RuntimeError(f"API返回choices为空或不存在，完整返回前2000字符: {repr(resp_json)[:2000]}")

    first = choices[0]
    if not isinstance(first, dict):
        raise RuntimeError(f"choices[0]不是对象: {repr(first)[:1000]}")

    msg = first.get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if content is not None:
            return str(content)

    # 兼容部分接口返回 text 字段
    if first.get("text") is not None:
        return str(first.get("text"))

    raise RuntimeError(f"choices[0]中找不到 message.content/text，choices[0]={repr(first)[:2000]}")



def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def _hard_timeout_handler(signum, frame):
    raise TimeoutError("API调用超过硬超时时间")


def _extract_openai_response_content(resp_obj) -> str:
    """兼容 OpenAI SDK 对象和 dict，安全提取模型输出文本。"""
    if isinstance(resp_obj, dict):
        if resp_obj.get("error"):
            raise RuntimeError(f"API返回error: {resp_obj.get('error')}")
        choices = resp_obj.get("choices")
        if not isinstance(choices, list) or len(choices) == 0:
            raise RuntimeError(f"API返回choices为空或不存在: {repr(resp_obj)[:2000]}")
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict):
                content = msg.get("content")
                if content:
                    return str(content)
                reasoning_content = msg.get("reasoning_content")
                if reasoning_content:
                    return str(reasoning_content)
            text = first.get("text")
            if text:
                return str(text)
        raise RuntimeError(f"choices[0]结构异常: {repr(first)[:2000]}")

    choices = getattr(resp_obj, "choices", None)
    if not choices:
        raise RuntimeError(f"API响应choices为空或不存在；完整响应前2000字符={repr(resp_obj)[:2000]}")

    first = choices[0]
    message = getattr(first, "message", None)
    if message is not None:
        content = getattr(message, "content", None)
        if content:
            return str(content)

        reasoning_content = getattr(message, "reasoning_content", None)
        if reasoning_content:
            return str(reasoning_content)

    text = getattr(first, "text", None)
    if text:
        return str(text)

    raise RuntimeError(f"响应中没有可用文本；完整响应前2000字符={repr(resp_obj)[:2000]}")


def call_model_api(question: str, client: OpenAI, model: str, max_retries: int = 3, retry_delay: float = 2.0, timeout: float = 120) -> str:
    """
    调用OpenAI兼容模型API。

    当前逻辑：
    - 使用 stream=True；
    - 持续累加模型输出；
    - 如果模型复读/长时间输出，超过 timeout 秒就主动截断；
    - 截断时返回已经生成的内容，而不是等待完整结束。
    """
    timeout = float(timeout or 120)

    for attempt in range(max_retries):
        try:
            start_time = time.monotonic()

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant."
                    },
                    {
                        "role": "user",
                        "content": question
                    }
                ],
                temperature=0.1,
                max_tokens=4096,
                stream=True,
            )

            full_response = ""
            truncated = False

            for chunk in response:
                elapsed = time.monotonic() - start_time

                # 关键：总生成时长超过 timeout，直接停止读取流，并保存已有内容
                if elapsed >= timeout:
                    truncated = True
                    print(f"⚠️ 单条生成超过 {timeout:.0f} 秒，已截断并保存已有输出。", flush=True)
                    break

                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue

                first = choices[0]
                delta = getattr(first, "delta", None)

                if delta is not None:
                    content = getattr(delta, "content", None)
                    if content:
                        full_response += str(content)
                        continue

                    # 兼容部分推理模型字段
                    reasoning_content = getattr(delta, "reasoning_content", None)
                    if reasoning_content:
                        full_response += str(reasoning_content)
                        continue

                # 兼容非标准流式字段
                text = getattr(first, "text", None)
                if text:
                    full_response += str(text)

            full_response = full_response.strip()

            if full_response:
                if truncated:
                    full_response += "\n\n[TRUNCATED_BY_TIMEOUT]"
                return full_response

            # 如果没有任何内容，才视为失败并重试
            raise RuntimeError("API流式返回为空，未获得任何模型输出")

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


def process_single_file(input_file: str, output_file: str, client: OpenAI, args):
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
        model_response = call_model_api(
            question, 
            client,
            args.model,
            max_retries=args.max_retries,
            retry_delay=args.retry_delay,
            timeout=args.timeout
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
    parser.add_argument(
        '--base_url',
        type=str,
        default=os.getenv('OPENAI_BASE_URL', ''),
        help='OpenAI-compatible API base URL; may also be set with OPENAI_BASE_URL',
    )
    parser.add_argument(
        '--api_key',
        type=str,
        default=os.getenv('OPENAI_API_KEY', ''),
        help='API key; may also be set with OPENAI_API_KEY',
    )
    parser.add_argument(
        '--model',
        type=str,
        default=os.getenv('MODEL_NAME', ''),
        help='Exact model identifier; may also be set with MODEL_NAME',
    )
    parser.add_argument('--max_retries', type=int, default=3, help='API调用最大重试次数')
    parser.add_argument('--retry_delay', type=float, default=1.0, help='重试延迟(秒)')
    parser.add_argument('--request_interval', type=float, default=0.5, help='每次请求间隔(秒)')
    parser.add_argument("--timeout", type=float, default=120, help="单次API请求超时时间，单位秒，默认120")
    
    args = parser.parse_args()

    if not args.base_url:
        parser.error('Missing --base_url or OPENAI_BASE_URL.')
    if not args.model:
        parser.error('Missing --model or MODEL_NAME.')

    # Some self-hosted endpoints do not require authentication, but the
    # OpenAI client still expects a non-empty api_key value.
    client = OpenAI(
        base_url=args.base_url,
        api_key=args.api_key or 'EMPTY',
    )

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
    print(f"配置: 模型={args.model}, 最大重试={args.max_retries}, 重试延迟={args.retry_delay}秒, 请求间隔={args.request_interval}秒\n", flush=True)
    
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
            data_count, success_count, fail_count = process_single_file(input_file, output_file, client, args)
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