import os
from typing import List, Optional
from datasets import load_from_disk, concatenate_datasets, DatasetDict

def load_and_merge_from_disk(base_dir: str, subsets: List[str], split_name: str = 'train') -> Optional[DatasetDict]:
    """
    从指定磁盘路径加载多个子集并合并为一个 DatasetDict。
    
    Args:
        base_dir (str): 数据集存储的根目录。
        subsets (List[str]): 需要加载的子集文件夹名称列表。
        split_name (str): 指定要加载的分支名称，例如 'train' 或 'test'。默认为 'train'。
        
    Returns:
        DatasetDict: 包含合并后指定 split 的数据集对象。
                     例如: DatasetDict({'test': CombinedDataset...})
    """
    all_datasets = []
    print(f"准备从 {base_dir} 加载并合并 {len(subsets)} 个子集的 [{split_name}] 分支...")

    # 循环加载
    for subset_name in subsets:
        path = os.path.join(base_dir, subset_name)
        
        if os.path.exists(path):
            try:
                # 加载单个子集 (这通常是一个 DatasetDict)
                ds = load_from_disk(path, keep_in_memory=True)
                
                # [修改点] 根据参数动态检查并提取分支
                if split_name in ds:
                    all_datasets.append(ds[split_name])
                    print(f"  - ✅ 已加载 {subset_name:<25} | 分支: {split_name} (数量: {len(ds[split_name])})")
                else:
                    print(f"  - ⚠️ 跳过 {subset_name}: 未找到 '{split_name}' 分支")
            except Exception as e:
                print(f"  - ❌ 加载 {subset_name} 失败: {e}")
        else:
            print(f"  - ⚠️ 警告: 路径不存在 {path}")

    # 合并逻辑
    if all_datasets:
        print(f"正在合并 {len(all_datasets)} 个数据集...")
        full_dataset = concatenate_datasets(all_datasets)
        
        # [修改点] 重新封装成 DatasetDict，Key 使用传入的 split_name
        # final_dataset = DatasetDict({
        #     split_name: full_dataset
        # })
        return full_dataset
    else:
        print(f"❌ 未能加载任何 [{split_name}] 分支的有效数据。")
        return None


if __name__ == "__main__":
    # 1. 定义配置
    BASE_DIR = ""
    
    SUBSETS = [
        'Algebra', 'Analytic_Geometry', 'Calculus_and_Vector', 
        'Plane_Geometry', 'Solid_Geometry', 'Statistics', 
        'Transformational_Geometry', 'Trigonometry'
    ]

    # 2. 调用函数 (这里演示加载 'train' 分支)
    # 返回的 dataset 现在直接就是一个 Dataset 对象
    dataset = load_and_merge_from_disk(BASE_DIR, SUBSETS, split_name='test')
    # dataset = load_from_disk(BASE_DIR)
    # dataset = dataset.select(range(8000))
    # print(f"列名称: {train_dataset.column_names}")
    # print(f"训练集列的详细信息: {train_dataset.features}")
    # print(f"训练集样例: {train_dataset[0]}")

    # 3. 验证结果
    if dataset:
        print("\n=== 🎉 合并成功 ===")
        print(f"总数据量: {len(dataset)}")
        
        # 现在可以直接调用 train_test_split 了！
        # print("尝试进行划分测试...")
        # split_ds = dataset.train_test_split(test_size=0.05, seed=42)
        # print(f"划分结果: {split_ds}")
        
        print(f"列名称: {dataset.column_names}")
        print(f"列的详细信息: {dataset.features}")
    else:
        print("\n=== 😭 合并失败 ===")