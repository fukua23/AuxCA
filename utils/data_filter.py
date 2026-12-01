import os
from datasets import load_from_disk, DatasetDict

# ================= 配置区域 =================

# 1. 输入路径 (上一轮 GLM 筛选后的数据集路径)
# 假设你已经把 GLM 的筛选结果整理成了 HuggingFace Dataset 格式
INPUT_BASE_DIR = ""

# 2. 输出路径 (最终清洗完成的路径)
OUTPUT_BASE_DIR = ""

# 3. 子集列表
SUBSETS = [
    'Algebra', 'Analytic_Geometry', 'Calculus_and_Vector', 
    'Plane_Geometry', 'Solid_Geometry', 'Statistics', 
    'Transformational_Geometry', 'Trigonometry'
]

# 4. 并发数
NUM_PROC = 8

# ================= 核心过滤函数 =================

def has_boxed_tag(example):
    """
    检查 solution_interleave 字段中是否包含 \\boxed 字符串
    """
    interleave_data = example.get('solution_interleave')
    
    # 1. 如果数据为空，直接丢弃
    if not interleave_data:
        return False
    
    solution_text_parts = []
    # 2. 处理 List 结构 (标准格式: [{'type': 'text', 'content': '...'}, ...])
    if example.get('solution_interleave'):
        for item in example['solution_interleave']:
            if item.get('type') == 'text':
                solution_text_parts.append(item['content'])
    
    solution_full_text = "\n".join(solution_text_parts)
    
    # print(f"Full Text Extracted: {solution_full_text}\n")  # 调试输出
    # result = "\\boxed" in solution_full_text
    # print(f"result: {result}\n")  # 调试输出
    # input("Press Enter to continue...")  # 暂停，便于查看输出

    # 4. 核心判断：检查是否有 \boxed
    # 注意：Python中反斜杠需要转义，所以是 "\\boxed"
    return "\\boxed" in solution_full_text

# ================= 主逻辑 =================

def main():
    print(f"🚀 开始执行 \\boxed 标签清洗任务")
    print(f"📂 输入: {INPUT_BASE_DIR}")
    print(f"📂 输出: {OUTPUT_BASE_DIR}\n")

    for subset_name in SUBSETS:
        src_path = os.path.join(INPUT_BASE_DIR, subset_name)
        tgt_path = os.path.join(OUTPUT_BASE_DIR, subset_name)
        
        if not os.path.exists(src_path):
            print(f"⚠️ 跳过不存在的子集: {subset_name}")
            continue

        print(f"正在处理子集: {subset_name} ...")
        
        try:
            # 1. 加载数据集
            dataset_dict = load_from_disk(src_path)

            # 为了调试方便，先只处理前几条数据
            # dataset_dict = DatasetDict({
            #     k: v.select(range(min(len(v), 5))) 
            #     for k, v in dataset_dict.items()
            # })
            
            filtered_splits = {}
            
            # 2. 遍历 train 和 test
            for split_name in dataset_dict.keys():
                ds = dataset_dict[split_name]
                original_len = len(ds)
                
                # 执行过滤
                filtered_ds = ds.filter(
                    has_boxed_tag,
                    num_proc=NUM_PROC,
                    desc=f"Filtering boxed ({split_name})"
                )
                
                filtered_len = len(filtered_ds)
                filtered_splits[split_name] = filtered_ds
                
                # 打印保留比例
                ratio = (filtered_len / original_len * 100) if original_len > 0 else 0
                print(f"  - [{split_name}] {original_len} -> {filtered_len} (保留率: {ratio:.2f}%)")

            # 3. 保存
            if filtered_splits:
                new_dataset_dict = DatasetDict(filtered_splits)
                new_dataset_dict.save_to_disk(tgt_path)
                print(f"  ✅ 已保存至: {tgt_path}\n")
            else:
                print("  ⚠️ 该子集没有剩余数据，未保存。\n")

        except Exception as e:
            print(f"  ❌ 处理 {subset_name} 失败: {e}\n")

    print("="*30)
    print("所有清洗任务完成！")

if __name__ == "__main__":
    main()