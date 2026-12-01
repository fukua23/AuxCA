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


import os

import torch

import math
from datasets import load_from_disk
from utils.data_load import load_and_merge_from_disk
from utils.format_reward import strict_format_reward as think_format_reward
from utils.accuracy_reward import glm_accuracy_reward as accuracy_reward

from trl import (
    GRPOConfig,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from grpo_auxca import AuxiliaryTrainer

from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoModel, Qwen3VLForConditionalGeneration
import time


# 1. 定义配置
BASE_DIR = ""

SUBSETS = [
    # 'Algebra', 
    # 'Analytic_Geometry', 
    # 'Calculus_and_Vector', 
    'Plane_Geometry', 
    # 'Solid_Geometry', 
    # 'Statistics', 
    # 'Transformational_Geometry', 
    # 'Trigonometry'
]

if __name__ == "__main__":
    parser = TrlParser((ScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()


    ################
    # Model
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    training_args.model_init_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
    )

    # 禁止生成 <|image_pad|> token, 避免模型生成非法视觉 token
    bad_token_id = 151655  # <|image_pad|>
    logit_bias = {bad_token_id: -math.inf}  

    training_args.generation_kwargs = {
        "logit_bias": logit_bias,
    }
    print(f"🚫 禁止生成的 token ID 列表: {list(logit_bias.keys())}")

    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        # Passing None would not be treated the same as omitting the argument, so we include it only when valid.
        training_args.model_init_kwargs["device_map"] = get_kbit_device_map()
        training_args.model_init_kwargs["quantization_config"] = quantization_config


    ################
    # Dataset
    ################
    dataset = load_and_merge_from_disk(BASE_DIR, SUBSETS, split_name='train').select(range(64))
    # dataset = load_from_disk(BASE_DIR)
    # print(f"dataset.features: {dataset.features}")
    # input("Press Enter to continue...")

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
        "Output: <think>(1) Since AB=AC... triangles are similar. (2) From similarity... AB=2\\sqrt{3}. (3) Extend BD... FA is tangent.<think>\n"
        "Therefore, the final answer is \\boxed{<1>Yes</1><2>2\\sqrt{3}</2><3>Tangent</3>}"
    )  

    # SYSTEM_PROMPT = (
    #     "You are a helpful assistant capable of solving complex mathematical problems with visual aids. "
    #     "When presented with a problem and an image, you should:\n"
    #     "1. Analyze the visual information in the image carefully (e.g., geometric shapes, function graphs, coordinate systems).\n"
    #     "2. Think step-by-step to solve the problem. Enclose your reasoning process within <think>...</think> tags. "
    #     "In your thinking process, explicitly mention how the visual elements or any necessary auxiliary constructions help you reach the solution.\n"
    #     "3. Provide the final answer clearly and concisely. Enclose the final answer within \\boxed{...} for easy extraction.\n"
    #     "For example: <think>From the graph, I can see that the function intersects the x-axis at...</think>\n"
    #     "The final answer is \\boxed{...}"
    # )

    def make_conversation(example):
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["problem"]},
        ]
        return {"prompt": prompt}

    dataset = dataset.map(
        make_conversation,
        num_proc=32,
        desc="Making conversation",
    )

    def rename_images(example):
        """
        转换函数：重命名列
        """
        return {
            "image_raw": example["question_image"], 
            "image": example["solution_image"],
            "solution": example["answer"] 
        }
    
    dataset = dataset.map(
        rename_images,
        remove_columns=["question_image", "solution_image", "answer"],
        num_proc=32,
        desc="Renaming"
    )

    # Filter have big images
    # def filter_big_images(example):
    #     image = example["image"]
    #     image_raw = example["image_raw"]
    #     image_ok = image.size[0] <= 512 and image.size[1] <= 512
    #     image_raw_ok = image_raw.size[0] <= 512 and image_raw.size[1] <= 512
    #     return image_ok and image_raw_ok

    # dataset = dataset.filter(
    #     filter_big_images,
    #     num_proc=32,
    #     desc="Filtering big images"
    # )

    def convert_to_rgb(example):
        image = example["image"]
        if image.mode != "RGB":
            image = image.convert("RGB")
        example["image"] = image

        image_raw = example["image_raw"]
        if image_raw.mode != "RGB":
            image_raw = image_raw.convert("RGB")
        example["image_raw"] = image_raw
        return example

    dataset = dataset.map(
        convert_to_rgb,
        num_proc=32,
        desc="Converting to RGB"
    )

    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"] # if training_args.eval_strategy != "no" else None

    # =================================================================
    # 【新增代码】: 交换评估集中的 image 和 image_raw 列
    # =================================================================
    if eval_dataset is not None:
        def swap_eval_images(example):
            # Python 风格的变量交换
            example["image"], example["image_raw"] = example["image_raw"], example["image"]
            return example

        print("🔄 Swapping 'image' and 'image_raw' for evaluation dataset...")
        eval_dataset = eval_dataset.map(
            swap_eval_images, 
            desc="Swapping images for eval"
        )
    # =================================================================

    # -------------------------------------------------------------------------
    print(f"✅ Loaded dataset with {len(train_dataset)} training samples and {len(eval_dataset) if eval_dataset is not None else 0} evaluation samples.")

    ################
    # Model Loading 
    ################
    print(f"Loading Base Model from: {model_args.model_name_or_path}")
    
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

    # -------------------------------------------------------------------------
    ################
    # Training
    ################
    trainer = AuxiliaryTrainer(
        model=model,
        args=training_args,
        reward_funcs=[think_format_reward, accuracy_reward],
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=get_peft_config(model_args),
    )

    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
