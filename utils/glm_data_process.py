import os
import time
import base64
import io
from PIL import Image
from datasets import load_from_disk, DatasetDict, load_dataset, concatenate_datasets
from data_load import load_and_merge_from_disk
# [修改点 1] 引入新的客户端
from zai import ZhipuAiClient

import pandas as pd
from collections import Counter
import re

# ================= 配置区域 =================

# 1. 你的智谱AI API Key
ZHIPU_API_KEY = "" 

# 2. 模型选择 (使用 4.5v)
MODEL_NAME = "glm-4.5v" 

# 3. 输入和输出路径
INPUT_BASE_DIR = ""
OUTPUT_BASE_DIR = ""

BASE_DIR = ""
# 4. 子集列表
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

# 5.并发数量 (Thinking 模式耗时较长，建议并发数不要过高，防止超时)
NUM_PROC = 16 

# ================= 功能函数 =================

def image_to_base64_url(image):
    """
    将 PIL Image 转换为 Data URL 格式 (data:image/png;base64,...)
    这是本地图片上传给 API 的标准格式
    """
    if image is None:
        return ""
    buffered = io.BytesIO()
    # 统一转为 PNG 避免格式兼容问题
    image.save(buffered, format="PNG")
    b64_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return f"data:image/png;base64,{b64_str}"

def check_is_auxiliary_via_api(example):
    """
    核心处理函数：调用 GLM-4.5V (Thinking模式) 进行判断
    """
    q_img = example.get('question_images')[0]
    s_img = example.get('solution_images')[0]
    
    if q_img is None or s_img is None:
        return {"keep_row": False, "reasoning": "Missing Image"}

    # 1. 图片转码
    try:
        q_url = image_to_base64_url(q_img)
        s_url = image_to_base64_url(s_img)
    except Exception as e:
        print(f"图片转码失败: {e}")
        return {"keep_row": False, "reasoning": "Image Error"}

    # 2. 构造 Prompt
    # [修改点 2] 针对 Thinking 模式优化 Prompt
    # 不再强求只输出YES/NO，而是让它先分析，最后总结。
    prompt_text = (
        "我将给你展示两张几何图片。第一张是【题目原图】，第二张是【辅助图】。\n"
        "请仔细观察这两张图。\n"
        "任务：判断【辅助图】是否仅仅是在【题目原图】的基础上添加了辅助线（如虚线、红线、延长线等）或者其他字母或字符标记得到的，而几何主体的形状和位置没有改变？\n"
        "如果是，请只回答：YES\n"
        "如果【辅助图】是完全不同的图，或者与【题目原图】相差很大，请回答：NO\n"
        "请在推理结束后，另起一行，**仅输出结论字符串（“<|begin_of_box|>YES<|end_of_box|>”或“<|begin_of_box|>NO<|end_of_box|>”）**，即：\n"
        "如果是辅助线关系，请输出：<|begin_of_box|>YES<|end_of_box|>\n"
        "如果不是，请输出：<|begin_of_box|>NO<|end_of_box|>"
    )

    # 3. 初始化客户端 (在进程内初始化)
    client = ZhipuAiClient(api_key=ZHIPU_API_KEY)
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            # [修改点 3] 使用新的 API 结构和 thinking 参数
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": q_url} # 图1
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": s_url} # 图2
                            },
                            {
                                "type": "text", 
                                "text": prompt_text
                            }
                        ]
                    }
                ],
                # 启用推理模式
                thinking={
                    "type": "enabled"
                }
            )
            
            # 获取模型回复的内容
            content = response.choices[0].message.content
            # print(f"模型回复: {content}")
            
            # 简单的解析逻辑
            if "<|begin_of_box|>YES<|end_of_box|>" in content:
                return {"keep_row": True}
            elif "<|begin_of_box|>NO<|end_of_box|>" in content:
                return {"keep_row": False}
            else:
                # 兜底策略：如果模型没按格式输出，尝试在文中找关键字，但 GLM-4.5V 通常很听话
                if "YES" in content and "NO" not in content:
                    return {"keep_row": True}
                return {"keep_row": False}

        except Exception as e:
            if attempt == max_retries - 1:
                print(f"  [API Error] {e}")
                return {"keep_row": False}
            time.sleep(2) # 遇到错误稍微多睡一会

    return {"keep_row": False}

# ================= 主逻辑 (保持不变) =================

def main():
    print(f"🚀 开始基于 {MODEL_NAME} (Thinking Enabled) 进行数据清洗...")
    print(f"源路径: {INPUT_BASE_DIR}")
    print(f"保存路径: {OUTPUT_BASE_DIR}\n")

    if not ZHIPU_API_KEY:
        print("❌ 错误：请先填写 ZHIPU_API_KEY！")
        return

    for subset_name in SUBSETS:
        print(f"📂 正在处理子集: {subset_name} ...")
        
        src_path = os.path.join(INPUT_BASE_DIR, subset_name)
        tgt_path = os.path.join(OUTPUT_BASE_DIR, subset_name)
        
        if not os.path.exists(src_path):
            print(f"  ⚠️ 跳过：路径不存在 {src_path}")
            continue

        try:
            dataset_dict = load_from_disk(src_path)
            filtered_splits = {}

            for split_name in dataset_dict.keys():
                ds = dataset_dict[split_name]
                print(f"  ➡️ 处理 [{split_name}] 分支 (原始数量: {len(ds)}) ...")
                
                # 这一步非常耗时，建议先 select(10) 测试一下
                # ds = ds.select(range(10)) 
                
                mapped_ds = ds.map(
                    check_is_auxiliary_via_api,
                    num_proc=NUM_PROC,
                    desc=f"Thinking & Filtering ({split_name})"
                )

                filtered_ds = mapped_ds.filter(lambda x: x['keep_row'])
                
                # 移除临时列
                final_ds = filtered_ds.remove_columns(["keep_row"])
                
                filtered_splits[split_name] = final_ds
                print(f"    ✅ 筛选完成: {len(ds)} -> {len(final_ds)} (保留率: {len(final_ds)/len(ds) if len(ds)>0 else 0:.1%})")

            if filtered_splits:
                new_dict = DatasetDict(filtered_splits)
                new_dict.save_to_disk(tgt_path)
                print(f"  💾 已保存至: {tgt_path}\n")
            

        except Exception as e:
            print(f"  ❌ 处理 {subset_name} 失败: {e}\n")
            import traceback
            traceback.print_exc()

    print("="*30)
    print("所有任务处理完成！")

if __name__ == "__main__":
    main()
    pass
