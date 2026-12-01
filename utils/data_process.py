import os
from datasets import load_dataset
from datasets import DatasetDict
from data_load import load_and_merge_from_disk

# ================= 配置区域 =================
# 1. 定义所有需要处理的子集名称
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

# 2. 定义输入缓存路径
CACHE_DIR = ""

# 3. 定义输出保存的根路径
OUTPUT_INSTRUCT_DIR = ""

OUTPUT_BENCH_DIR = ""

# 4. 定义测试集比例 (New)
TEST_SIZE = 0.05
SEED = 42  # 固定随机种子，保证每次运行划分结果一致

# 5. 定义最终想要的列顺序
NEW_INSTRUCT_COLUMN_ORDER = [
    'id', 
    'problem', 
    'question_interleave', 
    'question_image', 
    'solution_interleave', 
    'solution_image', 
    'answer', 
    'options', 
    'knowledge', 
    'subknowledge'
]

NEW_BENCH_COLUMN_ORDER = [
    'id', 
    'problem', 
    'question_interleave', 
    'question_images', 
    'solution_interleave', 
    'solution_images', 
    'answer', 
    'knowledge', 
    'subknowledge'
]

BASE_DIR = ""

# ================= 功能函数定义 =================

def filter_has_both_images(example):
    """
    过滤函数：保留 'question_images' 和 'solution_images' 列表长度都严格为 1 的数据
    """
    q_imgs = example['question_images'] if example['question_images'] is not None else []
    s_imgs = example['solution_images'] if example['solution_images'] is not None else []
    return len(q_imgs) == 1 and len(s_imgs) == 1

def flatten_and_rename_images(example):
    """
    转换函数：从列表中取出唯一的图片对象，并重命名列
    """
    return {
        "question_image": example["question_images"][0], 
        "solution_image": example["solution_images"][0] 
    }

def extract_problem_text(example):
    """
    提取函数：从 question_interleave 中解析出纯文本 problem
    """
    interleave_list = example.get('question_interleave', [])
    if interleave_list is None:
        interleave_list = []
    
    text_parts = []
    for item in interleave_list:
        if isinstance(item, dict) and item.get('type') == 'text':
            content = item.get('content', '')
            if content:
                text_parts.append(content)
    
    return {"problem": "\n".join(text_parts)}

# ================= 主处理循环 =================

def process_math_canvas_instruct():
    print(f"开始批量处理MathAuxiliary-Instruct，共 {len(SUBSETS)} 个子集...")
    print(f"划分配置: 测试集占比 {TEST_SIZE*100}%, 随机种子 {SEED}\n")

    for index, subset_name in enumerate(SUBSETS):
        print(f"[{index+1}/{len(SUBSETS)}] 正在处理子集: {subset_name} ...")
        
        try:
            # 1. 加载子集
            raw_dataset_dict = load_dataset(
                "shiwk24/MathCanvas-Instruct", 
                subset_name, 
                cache_dir=CACHE_DIR
            )
            
            # [修改点 1] 明确提取 'train' 分支进行处理
            # 只有先提取成 Dataset 对象，后续处理才更方便，最后再 split 变回 DatasetDict
            if 'train' in raw_dataset_dict:
                dataset = raw_dataset_dict['train']
            else:
                print(f"  ⚠️ 警告: 子集 {subset_name} 没有 'train' 分支，跳过。")
                continue

            print(f"  - 原始数据量: {len(dataset)}")

            # 2. 执行过滤
            filtered_dataset = dataset.filter(filter_has_both_images, num_proc=8)
            print(f"  - 过滤后数据量: {len(filtered_dataset)}")

            # 3. 执行转换 A: 图片 Flatten & Rename
            processed_dataset = filtered_dataset.map(
                flatten_and_rename_images,
                remove_columns=["question_images", "solution_images"], 
                num_proc=8,
                desc="Flattening Images"
            )

            # 4. 执行转换 B: 提取 Problem 文本
            processed_dataset = processed_dataset.map(
                extract_problem_text,
                num_proc=8,
                desc="Extracting Problem Text"
            )

            # 5. 调整列顺序
            final_dataset = processed_dataset.select_columns(NEW_INSTRUCT_COLUMN_ORDER)

            # [修改点 2] 在保存前进行训练集/测试集划分
            # 这会返回一个 DatasetDict，包含 'train' 和 'test' 两个 key
            split_dataset_dict = final_dataset.train_test_split(
                test_size=TEST_SIZE, 
                seed=SEED
            )
            
            print(f"  - 划分完成: Train={len(split_dataset_dict['train'])}, Test={len(split_dataset_dict['test'])}")

            # 6. 保存到磁盘
            # 当对 DatasetDict 执行 save_to_disk 时，会自动创建 train/ 和 test/ 目录
            save_path = os.path.join(OUTPUT_INSTRUCT_DIR, subset_name)
            split_dataset_dict.save_to_disk(save_path)
            
            print(f"  ✅ 已保存至: {save_path}\n")

        except Exception as e:
            print(f"  ❌ 处理子集 {subset_name} 时发生错误: {e}\n")
            # 打印详细报错以便调试
            import traceback
            traceback.print_exc()

    print("="*30)
    print("所有任务处理完成！")

def process_math_canvas_bench():
    print(f"开始批量处理MathAuxiliary-Bench，共 {len(SUBSETS)} 个子集...")

    for index, subset_name in enumerate(SUBSETS):
        print(f"[{index+1}/{len(SUBSETS)}] 正在处理子集: {subset_name} ...")
        
        try:
            # 1. 加载子集
            raw_dataset_dict = load_dataset(
                "shiwk24/MathCanvas-Bench", 
                subset_name, 
                cache_dir=CACHE_DIR
            )
            
            # [修改点 1] 明确提取 'train' 分支进行处理
            # 只有先提取成 Dataset 对象，后续处理才更方便，最后再 split 变回 DatasetDict
            if 'test' in raw_dataset_dict:
                dataset = raw_dataset_dict['test']
            else:
                print(f"  ⚠️ 警告: 子集 {subset_name} 没有 'test' 分支，跳过。")
                continue

            print(f"  - 原始数据量: {len(dataset)}")

            # # 2. 执行过滤
            # filtered_dataset = dataset.filter(filter_has_both_images, num_proc=8)
            # print(f"  - 过滤后数据量: {len(filtered_dataset)}")

            # # 3. 执行转换 A: 图片 Flatten & Rename
            # processed_dataset = filtered_dataset.map(
            #     flatten_and_rename_images,
            #     remove_columns=["question_images", "solution_images"], 
            #     num_proc=8,
            #     desc="Flattening Images"
            # )

            # 4. 执行转换 B: 提取 Problem 文本
            processed_dataset = dataset.map(
                extract_problem_text,
                num_proc=32,
                desc="Extracting Problem Text"
            )

            # 5. 调整列顺序
            final_dataset = processed_dataset.select_columns(NEW_BENCH_COLUMN_ORDER)

            # [修改点 2] 在保存前进行训练集/测试集划分
            # 这会返回一个 DatasetDict，包含 'test' 1个 key
            split_dataset_dict = DatasetDict({
                'test': final_dataset
            })
            
            print(f"Test={len(split_dataset_dict['test'])}")

            # 6. 保存到磁盘
            save_path = os.path.join(OUTPUT_BENCH_DIR, subset_name)
            split_dataset_dict.save_to_disk(save_path)
            
            print(f"  ✅ 已保存至: {save_path}\n")

        except Exception as e:
            print(f"  ❌ 处理子集 {subset_name} 时发生错误: {e}\n")
            # 打印详细报错以便调试
            import traceback
            traceback.print_exc()

    print("="*30)
    print("所有任务处理完成！")

def process_math_verse():
    ds = load_dataset("AI4Math/MathVerse", "testmini", cache_dir="")
    print(f"Total samples: {len(ds['testmini'])}")
    print(f"ds.features: {ds['testmini'].features}")

def process_math_vision():
    pass

if __name__ == "__main__":
    # process_math_canvas_instruct()
    process_math_verse()
    # dataset = load_and_merge_from_disk(BASE_DIR, SUBSETS, split_name='test')
    # print(f"Total samples after loading and merging: {len(dataset)}")
    # print(f"dataset.features: {dataset.features}")
    # print(f"dataset[0]: {dataset[0]}")