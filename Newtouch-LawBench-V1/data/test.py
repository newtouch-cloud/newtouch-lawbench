#!/usr/bin/env python3
"""
使用vLLM模型处理JSONL文件，规范化格式并删除年份标注
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Any
from openai import OpenAI
from tqdm import tqdm


def create_client(base_url: str = "http://localhost:8020/v1") -> OpenAI:
    """创建OpenAI客户端连接到vLLM服务"""
    return OpenAI(
        api_key="EMPTY",  # vLLM不需要API key
        base_url=base_url,
    )


def create_prompt(data: Dict[str, Any]) -> str:
    """创建处理提示词"""
    prompt = f"""请规范化以下JSON数据的格式，并执行以下操作：
1. 删除所有多余的不必要的符号等
2. 保持其他所有内容完全不变
3. 直接输出规范化后的JSON格式，不要添加任何解释

原始数据：
{json.dumps(data, ensure_ascii=False, indent=2)}

请直接输出处理后的JSON："""
    
    return prompt


def process_with_model(client: OpenAI, data: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """使用模型处理单条数据"""
    prompt = create_prompt(data)
    
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": "你是一个专业的数据处理助手，擅长规范化JSON数据格式。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,  # 低温度以获得更确定性的输出
            max_tokens=16384,
        )
        
        result_text = response.choices[0].message.content.strip()
        
        # 尝试提取JSON（如果模型输出包含markdown代码块）
        if "```json" in result_text:
            result_text = result_text.split("```json")[1].split("```")[0].strip()
        elif "```" in result_text:
            result_text = result_text.split("```")[1].split("```")[0].strip()
        
        # 解析JSON
        processed_data = json.loads(result_text)
        return processed_data
        
    except json.JSONDecodeError as e:
        print(f"JSON解析错误: {e}")
        print(f"模型输出: {result_text}")
        return data  # 返回原始数据
    except Exception as e:
        print(f"处理错误: {e}")
        return data  # 返回原始数据


def process_jsonl_file(
    input_file: str,
    output_file: str,
    base_url: str = "http://localhost:8020/v1",
    model_name: str = "/home/ubuntu/models/Qwen3-Next-80B-A3B-Instruct",
):
    """处理JSONL文件"""
    
    # 创建客户端
    client = create_client(base_url)
    
    # 读取输入文件
    input_path = Path(input_file)
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")
    
    # 读取所有行
    with open(input_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"读取到 {len(lines)} 条数据")
    
    # 处理每一行
    processed_data = []
    failed_count = 0
    
    for line in tqdm(lines, desc="处理数据"):
        line = line.strip()
        if not line:
            continue
            
        try:
            # 解析原始JSON
            data = json.loads(line)
            
            # 使用模型处理
            processed = process_with_model(client, data, model_name)
            processed_data.append(processed)
            
        except json.JSONDecodeError as e:
            print(f"\n原始数据JSON解析错误: {e}")
            print(f"问题行: {line[:100]}...")
            failed_count += 1
            continue
        except Exception as e:
            print(f"\n处理出错: {e}")
            failed_count += 1
            continue
    
    # 保存结果
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in processed_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"\n处理完成!")
    print(f"成功处理: {len(processed_data)} 条")
    print(f"失败: {failed_count} 条")
    print(f"结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="使用vLLM模型处理JSONL文件，规范化格式并删除年份标注"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="输入JSONL文件路径"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="输出JSONL文件路径"
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8020/v1",
        help="vLLM服务的base URL (默认: http://localhost:8020/v1)"
    )
    parser.add_argument(
        "--model",
        default="/home/ubuntu/models/Qwen3-Next-80B-A3B-Instruct",
        help="模型名称 (默认: /home/ubuntu/models/Qwen3-Next-80B-A3B-Instruct)"
    )
    
    args = parser.parse_args()
    
    process_jsonl_file(
        input_file=args.input,
        output_file=args.output,
        base_url=args.base_url,
        model_name=args.model
    )


if __name__ == "__main__":
    main()