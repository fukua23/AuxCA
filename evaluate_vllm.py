import json
import torch
from vllm import LLM, SamplingParams
from datasets import load_dataset, load_from_disk
from PIL import Image
import os
from utils.data_load import load_and_merge_from_disk
from transformers import AutoProcessor, AutoTokenizer
from tqdm import tqdm

# ⚠️ 必须包含这个工具，假设你的环境中已有 keye_vl_utils.py
# 如果没有，通常它就是 qwen_vl_utils 的重命名
from keye_vl_utils import process_vision_info
# from modelscope import AutoTokenizer, AutoModel



BASE_DIR = ""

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

# 获取当前进程 ID
pid = os.getpid()
output_dir = ""
os.makedirs(output_dir, exist_ok=True)

# ================= 配置区域 =================
# 模型路径 (请根据实际情况修改)
MODEL_PATH = ""

# 输出文件路径
OUTPUT_FILE = os.path.join(output_dir, f"16384_output_rank_{pid}.jsonl")

# 你的 System Prompt
SYSTEM_PROMPT = (
    "You are a helpful assistant capable of solving complex mathematical problems with visual aids. "
    "When presented with a problem and an image, you should:\n"
    "1. **Analyze the visual information** in the image carefully (e.g., geometric shapes, function graphs, coordinate systems), and please answer in English..\n"
    "2. **Think step-by-step** to solve the problem. In your thinking process, explicitly mention how the visual elements or any necessary auxiliary constructions help you reach the solution.\n"
    "3. **Provide the final answer** clearly and concisely based on the problem structure:\n"
    "   - For a **single question**, enclose the final answer within \\boxed{...}.\n"
    "   - For **multiple sub-questions** (e.g., labeled as (1), (2)...), output the answers sequentially using tags <1>...</1>, <2>...</2>, etc., and enclose the entire sequence within \\boxed{...}.\n\n"
)

# ================= 1. 初始化 vLLM =================
print("🚀 初始化 vLLM...")
llm = LLM(
    model=MODEL_PATH,
    trust_remote_code=True,  # 很多 VLM 需要这个
    dtype="bfloat16",
    gpu_memory_utilization=0.9, # 显存拉满，因为不需要给 PyTorch 留空间
    max_model_len=8192,         # 根据你的题目长度调整
    limit_mm_per_prompt={"image": 5}, # 限制每个 prompt 处理的图片数量
    tensor_parallel_size=2,   # 如果你是多卡运行，取消注释并设置卡数
)

# 设置采样参数 (Greedy Search 用于 Benchmark)
sampling_params = SamplingParams(
    temperature=0.3,
    max_tokens=8192,
    top_p=1.0,
    stop_token_ids=None, # 如果模型有特定的结束符可以在这里加
    skip_special_tokens=False
)

# 1. 先单独加载 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

# 2. 手动给 Tokenizer 打补丁 (修复报错的核心步骤)
# InternVL 源码试图访问这几个属性，但 Qwen2Tokenizer 默认没有，我们手动加上。
# 大多数 InternVL 版本使用的是 <img> 和 <IMG_CONTEXT>
if not hasattr(tokenizer, 'start_image_token'):
    tokenizer.start_image_token = "<img>"
if not hasattr(tokenizer, 'end_image_token'):
    tokenizer.end_image_token = "</img>"
if not hasattr(tokenizer, 'img_context_token'):
    tokenizer.img_context_token = "<IMG_CONTEXT>"

processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)

# ================= 2. 数据处理函数 =================
def prepare_inputs(dataset, processor):
    """
    根据官方示例，使用 processor 和 process_vision_info 构建输入
    """
    llm_inputs_list = []
    meta_data = [] 

    print(f"📦 正在处理 {len(dataset)} 条数据 (apply_chat_template + process_vision_info)...")
    
    for item in tqdm(dataset, desc="Preparing Inputs", unit="sample"):
        # --- A. 构建 Messages 结构 ---
        messages = []
        
        # 1. 加入 System Prompt (如果模型支持)
        if SYSTEM_PROMPT:
            messages.append({"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]})
            
        # 2. 准备 User Content
        user_content = []

        images = item.get('question_images') or []
        
        # 遍历列表中的每一张图片
        for image_obj in images:
            # 确保对象不为空（防止列表中有 None）
            if image_obj is not None:
                user_content.append({
                    "type": "image", 
                    "image": image_obj, 
                    # "min_pixels": ... # 可选参数
                    # "max_pixels": ... 
                })
        
        # # 处理图片
        # # 注意：process_vision_info 通常支持 PIL 对象、本地路径或 URL
        # # 这里直接传入 Dataset 中的 PIL Image 对象
        # if item.get('question_images') and len(item['question_images']) > 0:
        #     image_obj = item['question_images'][0]
        #     user_content.append({
        #         "type": "image", 
        #         "image": image_obj, 
        #         # "min_pixels": ... # 如果需要可以在这里加参数
        #         # "max_pixels": ... 
        #     })
        
        # 处理文本 (加上 /think 触发思考链，如果需要的话)
        # 假设你的 dataset 里 problem 字段就是题目
        problem_text = item.get('problem', '')
        # 如果你想强制模型思考，可以在这里拼上 /think，或者依赖 Prompt
        # final_text = f"{problem_text}\n请输出详细解题过程。" 
        final_text = problem_text # + "/no_think"
        
        user_content.append({"type": "text", "text": final_text})
        
        # 加入 User 消息
        messages.append({"role": "user", "content": user_content})

        # --- B. 利用官方工具处理 Vision Info ---
        # 这一步会把 image resize, pad 并提取出 grid 信息
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages)
        
        # --- C. 利用 Processor 生成 Prompt 文本 ---
        # 这一步会把 <image> token 插入到正确位置，并添加 generation prompt
        prompt = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        
        # --- D. 组装 vLLM 需要的输入字典 ---
        mm_data = {}
        if image_inputs is not None:
            mm_data["image"] = image_inputs
        if video_inputs is not None:
            mm_data["video"] = video_inputs
            
        # 构建单个样本的输入字典
        # 这里的 key 必须匹配 vLLM 的要求
        llm_input = {
            "prompt": prompt,
            "multi_modal_data": mm_data,
            # 如果 process_vision_info 返回了 kwargs (如视频 fps)，也需要传进去
            # 但在这里 process_vision_info(messages) 默认只返回两个值
            # 你的示例代码里用了 return_video_kwargs=True，如果有视频需求请对应修改
        }
        
        llm_inputs_list.append(llm_input)
        
        # 保存元数据以便后续对应 ID
        meta_data.append({
            "id": item['id'],
            "problem": problem_text,
            "solution": item.get('answer', '')
        })
        
    return llm_inputs_list, meta_data

# ================= 3. 加载与推理 =================

# 假设 dataset 已经加载好了，这里模拟一下
dataset = load_from_disk("")

# dataset = load_and_merge_from_disk(BASE_DIR, SUBSETS, split_name='test')
# print(f"✅ 成功加载数据集，包含 {len(dataset)} 条样本。")

# bench_pg_subset_path = ""
# bench_pg_subset_path = load_dataset("json", data_files=bench_pg_subset_path, split="train")
# ids = bench_pg_subset_path['id']
# dataset = dataset.filter(lambda example: example['id'] in ids, num_proc=32, desc="Filtering to Bench PG subset")
print(f"Filtered dataset to {len(dataset)} samples for evaluation.")

# 这里直接使用 inputs 列表
llm_inputs, meta_data = prepare_inputs(dataset, processor)# 传入你的 dataset 对象

print(f"🔥 开始推理 {len(llm_inputs)} 条数据...")
outputs = llm.generate(llm_inputs, sampling_params)

# ================= 4. 保存结果 =================
print(f"💾 正在保存结果到 {OUTPUT_FILE} ...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for i, output in enumerate(tqdm(outputs, desc="Saving", unit="sample")):
        # 获取生成的文本
        generated_text = output.outputs[0].text.strip()
        
        # 组合结果
        result_item = {
            "id": meta_data[i]['id'],
            "problem": meta_data[i]['problem'],
            "completion": generated_text, 
            'solution': meta_data[i]['solution']
        }
        
        # 写入 JSONL
        f.write(json.dumps(result_item, ensure_ascii=False) + "\n")

print("✅ 所有任务完成！")