import re

def strict_format_reward(completions: list[list[dict[str, str]]], **kwargs) -> list[float]:
    """
    Reward function that checks if the completion follows the strict format:
    1. Starts with <think> content </think>
    2. Contains \boxed{content} after the thinking block
    
    Args:
        completions: List of completions (standard TRL format).
        **kwargs: Additional arguments (ignored).
        
    Returns:
        List of rewards (1.0 for correct format, 0.0 for incorrect).
    """
    pattern = r"^<think>(?!.*<think>)(.*?)</think>.*?\\boxed\{.*?\}$"
    rewards = []
    for completion in completions:
        # 提取模型生成的文本内容
        # TRL 的 completions 通常是 list[list[dict]] 结构
        content = completion[0]["content"]
        
        # 使用 re.DOTALL 让 . 能匹配换行符，re.MULTILINE 让 ^ 匹配行首
        match = re.match(pattern, content, re.DOTALL | re.MULTILINE)
        
        # 匹配成功给 1.0 分，否则给 0.0 分
        rewards.append(1.0 if match else 0.0)
        
    return rewards