# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# /// script
# dependencies = [
#     "trl",
#     "Pillow>=9.4.0",
#     "peft",
#     "trackio",
#     "kernels",
# ]
# ///

"""
pip install pillow

# Tested on 8x H100 GPUs
accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/sft_vlm.py \
    --dataset_name HuggingFaceH4/llava-instruct-mix-vsft \
    --model_name_or_path llava-hf/llava-1.5-7b-hf \
    --gradient_accumulation_steps 8 \
    --output_dir LLaVA-1.5-7B-SFT \
    --dtype bfloat16

For LLaVA-NeXT, use:
    --model_name_or_path llava-hf/llava-v1.6-mistral-7b-hf

For meta-llama/Llama-3.2-11B-Vision-Instruct, use:
    --model_name_or_path meta-llama/Llama-3.2-11B-Vision-Instruct

accelerate launch \
    --config_file examples/accelerate_configs/deepspeed_zero3.yaml \
    examples/scripts/sft_vlm.py \
    --dataset_name HuggingFaceH4/llava-instruct-mix-vsft \
    --model_name_or_path HuggingFaceTB/SmolVLM-Instruct \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --output_dir SmolVLM-SFT \
    --dtype bfloat16 \
    --use_peft \
    --lora_target_modules down_proj, o_proj, k_proj, q_proj, gate_proj, up_proj, v_proj
"""

import os

import torch
from utils.data_load import load_and_merge_from_disk
from datasets import load_dataset, concatenate_datasets, load_from_disk
from transformers import AutoModelForImageTextToText, Qwen3VLForConditionalGeneration

from trl.trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    SFTTrainer,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
import re


DATA_DIR = ""

SUBSETS = [
    'Algebra', 
    'Analytic_Geometry', 
    'Calculus_and_Vector', 
    'Plane_Geometry', 
    'Solid_Geometry', 
    'Statistics', 
    'Transformational_Geometry', 
    'Trigonometry'
]

SYSTEM_PROMPT = (
    "You are a helpful assistant capable of solving complex mathematical problems with visual aids. "
    "When presented with a problem and an image, you should:\n"
    "1. **Strict Language Requirement**: Provide your entire response (including the thinking process and final answer) in **English only**. Do not include any characters or text from other languages.\n" 
    "2. **Analyze the visual information** in the image carefully (e.g., geometric shapes, function graphs, coordinate systems).\n"
    "3. **Think step-by-step** to solve the problem. Enclose your reasoning process within <think>...<think> tags. "
    "In your thinking process, explicitly mention how the visual elements or any necessary auxiliary constructions help you reach the solution.\n"
    "4. **Provide the final answer** clearly and concisely based on the problem structure:\n"
    "   - For a **single question**, enclose the final answer within \\boxed{...}.\n"
    "   - For **multiple sub-questions** (e.g., labeled as (1), (2)...), output the answers sequentially using tags <1>...</1>, <2>...</2>, etc., and enclose the entire sequence within \\boxed{...}.\n\n"
    "**Example 1 (Single Question):**\n"
    "Problem: As shown, cities A, B, and C lie on the same straight line... The distance between B and D is 20 km. How long is the total route?\n"
    "Output: <think>From the directions: ... [reasoning steps] ... Totaling approx 78.8 which rounds to 79.</think>\n"
    "Therefore, the final answer is \\boxed{79}\n\n"
    "**Example 2 (Multiple Sub-questions):**\n"
    "Problem: In the circle with center O... (1) Are triangles ABE and ADB similar? (2) Find AB. (3) Determine position relationship...\n"
    "Output: <think>(1) Since AB=AC... triangles are similar. (2) From similarity... AB=2\\sqrt{3}. (3) Extend BD... FA is tangent.</think>\n"
    "Therefore, the final answer is \\boxed{<1>Yes</1><2>2\\sqrt{3}</2><3>Tangent</3>}"
)


def filter_boxed(example):
    solution_text_parts = []
    
    # 从 solution_interleave 中提取纯文本，忽略中间步骤的图片
    if example.get('solution_interleave'):
        for item in example['solution_interleave']:
            if item.get('type') == 'text':
                solution_text_parts.append(item['content'])
    
    solution_full_text = "\n".join(solution_text_parts)
    # print(f"Solution Full Text: {solution_full_text}\n")  # 调试输出
    
    # 2. 使用正则表达式分离 "思考过程" 和 "最终答案"
    # 逻辑：寻找最后一个 \boxed，之前的是过程，之后(包含\boxed本身)的是答案
    # (?s) 开启 DOTALL 模式，让 . 可以匹配换行符
    # (.*) 贪婪匹配，会尽可能多地匹配文本，直到最后一部分满足 (\boxed.*)
    match = re.search(r"(?s)(.*)(\\boxed.*)", solution_full_text)
    
    if match:
        return True
    else:
        return False

def format_for_vlm(example):
    # 1. 准备 images 列
    # 假设你的原始数据里有 'image' 列且已经是 PIL 图片
    # 注意：TRL 要求 images 是一个 list，即使只有一张图
    if isinstance(example['solution_images'], list):
        images_list = example['solution_images']
    else:
        images_list = [example['solution_images']]
    
    # 2. 准备 messages 列
    system_prompt = [
        {"type": "text", "text": SYSTEM_PROMPT}
    ]

    # --- 构建 Assistant 输出 (解题过程 + 答案) ---
    question_text_parts = []
    
    # 从 solution_interleave 中提取纯文本，忽略中间步骤的图片
    if example.get('question_interleave'):
        for item in example['question_interleave']:
            if item.get('type') == 'text':
                question_text_parts.append(item['content'])
    question_full_text = "\n".join(question_text_parts)
    # print(f"Question Full Text: {question_full_text}\n")  # 调试输出

    # # 假设原始数据有 'question' (problem) 和 'answer' (solution)
    # user_content = []
    # for _ in images_list:
    #     user_content.append({"type": "image"})
    # user_content.append({"type": "text", "text": question_full_text})
    # ------------------ 修改开始 ------------------
    # 动态生成图片占位符：有几张图，就生成几个 {"type": "image"}
    image_placeholders = [{"type": "image"} for _ in range(len(images_list))]
    
    # 将占位符放在文本之前 (通常多模态模型的标准做法)
    user_content = image_placeholders + [{"type": "text", "text": question_full_text}]
    # ------------------ 修改结束 ------------------
    # user_content = [
    #     {"type": "image"},  # 图片通常放在最前面
    #     {"type": "text", "text": question_full_text}
    # ]
    # print(f"User Content: {user_content}\n")  # 调试输出
    # input("Press Enter to continue...")  # 暂停，便于查看
    
    # --- 构建 Assistant 输出 (解题过程 + 答案) ---
    solution_text_parts = []
    
    # 从 solution_interleave 中提取纯文本，忽略中间步骤的图片
    if example.get('solution_interleave'):
        for item in example['solution_interleave']:
            if item.get('type') == 'text':
                solution_text_parts.append(item['content'])
    
    solution_full_text = "\n".join(solution_text_parts)
    # print(f"Solution Full Text: {solution_full_text}\n")  # 调试输出

    # input("Press Enter to continue...")  # 暂停，便于查看输出
    
    # 2. 使用正则表达式分离 "思考过程" 和 "最终答案"
    # 逻辑：寻找最后一个 \boxed，之前的是过程，之后(包含\boxed本身)的是答案
    # (?s) 开启 DOTALL 模式，让 . 可以匹配换行符
    # (.*) 贪婪匹配，会尽可能多地匹配文本，直到最后一部分满足 (\boxed.*)
    match = re.search(r"(?s)(.*)(\\boxed.*)", solution_full_text)
    
    if match:
        # group(1) 是 \boxed 之前的内容 (即思考过程)
        solution_text = match.group(1).strip()
        # group(2) 是 \boxed 开始的内容 (即最终答案)
        final_answer = match.group(2).strip()
    else:
        # 兜底逻辑：如果文本里找不到 \boxed (有些脏数据可能没有)
        # 策略：将全部内容视为思考过程，答案设为 example['answer'] 或空
        print(f"Warning: No \\boxed found in solution for id {example.get('id', 'unknown')}")
        solution_text = solution_full_text.strip()
        final_answer = example.get('answer', '') # 或者用 ""
    
    # 3. 按照你的要求格式化 assistant_response
    assistant_response = f"<think>{solution_text}</think>\nTherefore, the final answer is{final_answer}"

    assistant_content = [
        {"type": "text", "text": assistant_response} 
    ]
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
        # {"role": "assistant", "content": assistant_content}
    ]
    completion =[
        {"role": "assistant", "content": assistant_content}
    ]
    
    return {
        "prompt": messages,
        "completion": completion,
        "images": images_list,
    }

# 使用 map 函数应用转换
# my_dataset = original_dataset.map(format_for_vlm)

def filter_long_images(example):
    return len(example['images']) < 2

if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    training_args.gradient_checkpointing_kwargs = dict(use_reentrant=False)
    training_args.max_length = None
    training_args.dataset_text_field = "messages"

    
    sft_data_path = ""
    print(f"💾 正在从磁盘加载 SFT 数据集: {sft_data_path}")
    dataset = load_from_disk(sft_data_path)

    dataset = dataset.filter(filter_long_images, num_proc=32)

    train_dataset = dataset["train"]
    test_dataset = dataset["test"] # if training_args.eval_strategy != "no" else None
    print(f"Final train_dataset size: {len(train_dataset)}")
    print(f"Final test_dataset size: {len(test_dataset)}")
    # print(f"train_dataset[0]: {train_dataset[0]}")
    # input("Press Enter to continue...")  # 暂停，方便查看输出

    ################
    # Model
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    # model = AutoModelForImageTextToText.from_pretrained(
    #     model_args.model_name_or_path, trust_remote_code=model_args.trust_remote_code, **model_kwargs
    # )

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        # device_map="auto", # 如果显存够，可以让 accelerate 自动处理；或者手动指定
    )

    if not hasattr(model.config, "vocab_size"):
    # 尝试从 tokenizer 获取（最稳妥）
        model.config.vocab_size = 151936
        print(f"✅ Manually set model.config.vocab_size = {151936}")

    ################
    # Training
    ################
    training_args.lr_scheduler_type = "cosine"
    training_args.warmup_steps = 0.1
    training_args.learning_rate = 1e-5

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    # if training_args.push_to_hub:
    #     trainer.push_to_hub(dataset_name=script_args.dataset_name)
