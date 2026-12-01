import json
import os
import concurrent.futures
from zai import ZhipuAiClient
from openai import OpenAI
import re
from datasets import load_dataset,concatenate_datasets
from tqdm import tqdm
from data_load import load_and_merge_from_disk

import threading
import queue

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

# 全局队列
log_queue = queue.Queue()

SUB_QUESTION_WEIGHTS = {2: [0.4348, 0.5652], 3: [0.2506, 0.3258, 0.4236], 4: [0.1616, 0.2101, 0.2732, 0.3551]}

# 获取当前进程 ID
pid = os.getpid()
output_dir = ""
os.makedirs(output_dir, exist_ok=True)
LOG_FILE = os.path.join(output_dir, f"evaluate_logs_rank_{pid}.jsonl")

def logger_worker():
    while True:
        item = log_queue.get()
        if item is None: break
        # 使用动态生成的 LOG_FILE
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush() # 建议加上 flush，防止断电丢失
        log_queue.task_done()

# 在主程序启动时开启日志线程
t = threading.Thread(target=logger_worker, daemon=True)
t.start()

# 初始化客户端
# ZHIPU_API_KEY = ""
# client = ZhipuAiClient(api_key=ZHIPU_API_KEY)

DEEPSEEK_API_KEY = ""

ANY_WHERE_API_KEY = ""

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
    # base_url="https://api.chatanywhere.tech/v1"
)

# judge_client = OpenAI(
#     base_url="http://localhost:8003/v1", 
#     api_key="EMPTY"
# )

# def call_glm_judge_zai(prompt_text, completion_text, standard_solution):
#     return 0

def call_glm_judge_zai(prompt_text, completion_text, standard_solution):
    """
    单个样本判分逻辑 (Worker Function)
    """
    # 构造判分 Prompt
    # 注意：如果不传 prompt_text (题目)，仅凭答案对比可能会丢失上下文，但在 kwargs 获取失败时也能运行
    # prompt_part = f"--- 题目信息 ---\n{prompt_text}\n\n" if prompt_text else ""
    
    input_data = {
        "question_text": prompt_text if prompt_text else "",
        "gt_answers": standard_solution,
        "prediction_solution": completion_text
    }
    

    judge_content = (
        "You are an expert mathematics teacher and a precise data evaluator.\n"
        "Your task is to analyze a given math problem, compare a predicted solution against a ground truth answer, and determine if the prediction is correct.\n"

        "**INPUT FORMAT:**\n"
        "You will be provided with a JSON string containing the following fields:\n"
        "- `question_text`: The full text of the mathematical problem.\n"
        "- `gt_answers`: A LIST of the final answers' strings (e.g., [\"5 cm\", \"10 cm\"]). Each element is the correct, final answer for a specific sub-question. This is the gold standard and no additional extraction is required.\n"
        "- `prediction_solution`: The full solution text from the model, from which you must extract the final answer(s).\n\n"

        "**TASK & OUTPUT REQUIREMENTS:**\n"
        "Your output must be a single, valid JSON object.\n"
        "The process involves two main steps: **Answer Parsing and Extraction** and **Correctness Judgment**.\n"
        "---\n\n"

        "### **Step 1: Answer Parsing and Extraction**\n\n"
        "Your task is to create a list of predicted answers (named `pred_answers`) based on the given `prediction_solution`. This list must match the provided list of correct answers (`gt_answers`) exactly.\n"
        "**Parsing and Extraction Rules:**\n"
        "- Your primary task is to **extract** the final answer(s) from the `prediction_solution` text to create the `pred_answers` list.\n"
        "- **IMPORTANT:** The answers to different sub-questions may appear in different places within the `prediction_solution`, not necessarily grouped together at the end. You must treat this as a **matching task**.\n"
        "- For each part of the `gt_answers` list, you must scan the **entire** `prediction_solution` to find the corresponding predicted answer. Look for explicit labels (e.g., \"(1)\", \"Part A\"), final conclusions, boxed answers (e.g., \\boxed{{...}}), or statements that directly answer a part of the original question.\n"
        "- The final `pred_answers` list **must have the exact same length as the `gt_answers` list**.\n"
        "- For each sub-question, if you cannot find a corresponding answer in the `prediction_solution`, you **must** use `null` as a placeholder in that position.\n"
        "**This rule is critical and applies in all cases where an answer is missing, including when the `prediction_solution` appears incomplete or is truncated before all sub-questions are addressed.**\n\n"
        "**CRITICAL RULE:** The final `gt_answers` and `pred_answers` lists **must** be of equal length. The number of parts in `gt_answers` dictates the required length.\n\n"

        "### **Step 2: Correctness Judgment**\n\n"
        "Your second task is to compare the `pred_answers` list against the `gt_answers` list, element by element.\n"
        "**Judgment Rules:**\n"
        "1. **Numerical Equivalence:** Treat numbers as correct if they are mathematically equivalent (e.g., `5`, `5.0`, `10/2`). Allow for minor floating-point rounding differences.\n"
        "2. **Textual Equivalence:** For text answers, judge based on semantic meaning, not exact matching. Ignore case, whitespace, and phrasing differences (e.g., \"CB is parallel to PD\" is equivalent to \"Line CB || Line PD\").\n"
        "3. **Generate Correctness List:** Create a boolean list named `correctness`. The i-th element is `true` if the i-th predicted answer is correct, `false` otherwise. This list **must** have the same length as the answer lists.\n\n"

        "**Final JSON Output Structure:**\n"
        "Your entire response must be a single, valid JSON object matching the schema below. Do not include any text outside of this JSON object.\n"
        "```json\n"
        "{{\n"
        # "  \"pred_answers\": [\n"
        # "    string or null,\n"
        # "    ...\n"
        # "  ]\n",
        "  \"correctness\": [\n"
        "    true/false,\n"
        "    ...\n"
        "  ]\n"
        "}}\n"
        "```\n\n"
        "**INPUT DATA:**\n"
        f"{input_data}\n\n"
        "Process this mathematical problem according to all requirements above. Ensure the output is valid JSON."
    )

    # print(f"GLM Judge Prompt:\n {judge_content}\n")
    # input("Press Enter to continue...")

    try:
        # response = client.chat.completions.create(
        #     model="glm-4.6",
        #     messages=[
        #         {
        #             "role": "user",
        #             "content": [{"type": "text", "text": judge_content}]
        #         }
        #     ],
        #     thinking={"type": "disabled"}, 
        #     temperature=0.01,
        #     # 【关键修改】：增加 max_tokens 以允许模型输出分析过程
        #     max_tokens=2048,  
        #     # 【可选】：强制 JSON 模式（如果 zai 库支持的话，不支持也没关系，Prompt里已经强调了）
        #     response_format={"type": "json_object"} 
        # )
        # # print(f"GLM Judge Raw Response:\n{response}\n")
        # clean_text = response.choices[0].message.content.strip()

        # print(f"client.url: {client.base_url}")

        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "user", "content": judge_content},
            ],
            response_format={
                'type': 'json_object'
            },
            temperature=0.0,
            stream=False,
        )
        # print(f"DeepSeek Judge Raw Response:\n{response}\n")
        # print(json.loads(response.choices[0].message.content))
        # input("Press Enter to continue...")
        clean_text = response.choices[0].message.content

        # print(1)
        
        # 1. 清洗数据：防止模型输出 Markdown 代码块格式 (```json ... ```)
        if clean_text.startswith("```"):
            clean_text = clean_text.strip("`")
            if clean_text.startswith("json"):
                clean_text = clean_text[4:] # 去掉 'json' 前缀

        try:
            # 2. 解析 JSON
            data = json.loads(clean_text, strict=False)
            # print(f"Parsed JSON Data:\n{data}\n")

            # 3. 获取 correctness 列表
            # 默认是个空列表，防止字段不存在报错
            correctness_list = data.get("correctness", [])
            # pred_answers = data.get("pred_answers", [])
            # print(f"Extracted correctness list: {correctness_list}\n")

            if not correctness_list:
                print("警告: correctness 列表为空")
                return 0.0

            # --- 判分策略 (二选一) ---

            # 策略 A: 严格模式 (Strict Mode)
            # 只有当所有子问题都为 True 时，才算 1.0 分，否则 0.0 分
            final_score = 1.0 if all(correctness_list) else 0.0

            n = len(correctness_list)
            weighted_score = 0.0

            if n==1:
                weighted_score = 1.0 if correctness_list[0] else 0.0
            elif n in SUB_QUESTION_WEIGHTS:
                weights = SUB_QUESTION_WEIGHTS[n]
                for i in range(n):
                    if correctness_list[i]:
                        weighted_score += weights[i]
            else:
                # 如果子问题数量不在预定义权重中，采用平均分配权重
                print(f"Warning: No predefined weights for {n} sub-questions. Using equal weights.")
                equal_weight = 1.0 / n
                for i in range(n):
                    if correctness_list[i]:
                        weighted_score += equal_weight

            # 策略 B: 部分给分模式 (Partial Credit)
            # 比如 3 个小问对了 2 个，得 0.66 分
            # final_score = sum(correctness_list) / len(correctness_list)

            log_data = {
                "prompt": prompt_text,
                "completion": completion_text,
                # "pred_answers": pred_answers,
                "gt": standard_solution,
                "correctness": correctness_list,
                "score": final_score,
                "weighted_score": weighted_score
            }
            log_queue.put(log_data) # 瞬间完成，不阻塞训练

            return final_score, weighted_score

        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}\n原文: {response}")
            return 0.0
        except Exception as e:
            print(f"未知错误: {e}")
            return 0.0

    except Exception as e:
        print(f"GLM Judge Error: {e}")
        return 0.0

def extract_prompt_text(prompt_data):
    """
    从复杂的 Chat 格式中提取纯文本题目
    """
    if not prompt_data:
        return ""
        
    # 1. 如果直接是字符串（非 Chat 格式的旧数据），直接返回
    if isinstance(prompt_data, str):
        return prompt_data

    # 2. 遍历消息列表，寻找 User 的发言
    # prompt_data 结构: [{'role': 'system', ...}, {'role': 'user', ...}]
    user_content = None
    for message in reversed(prompt_data): # 从后往前找，通常最后一个是当前问题
        if message.get('role') == 'user':
            user_content = message.get('content')
            break
    
    if user_content is None:
        return ""

    # 3. 解析 Content
    # 情况 A: Content 是纯字符串 -> "Calculate 1+1"
    if isinstance(user_content, str):
        return user_content
    
    # 情况 B: Content 是多模态列表 -> [{'type': 'image', ...}, {'type': 'text', 'text': '...'}]
    if isinstance(user_content, list):
        text_parts = []
        for item in user_content:
            if item.get('type') == 'text':
                text_parts.append(item.get('text', ''))
        return "\n".join(text_parts) # 拼接所有文本部分
    
    return ""

def parse_standard_solution(solution_text: str) -> list[str]:
    """
    解析 standard_solution (Ground Truth)。
    
    规则:
    1. 如果包含形如 <1>...</1>, <2>...</2> 的标签，则提取标签内部的内容作为列表元素。
    2. 如果不包含任何此类标签，则将整个字符串作为一个整体，作为列表的唯一元素。
    
    Args:
        solution_text (str): 原始的标准答案字符串。
        
    Returns:
        list[str]: 解析后的答案列表。
    """
    if not solution_text:
        return []

    # 正则表达式解释:
    # <(\d+)>  : 匹配开始标签，例如 <1>，并捕获数字部分到分组1
    # (.*?)    : 非贪婪匹配标签中间的任意内容，捕获到分组2 (即我们需要的答案)
    # </\1>    : 匹配结束标签，\1 引用分组1捕获的数字，确保开始和结束标签数字一致 (如 <1>...</1>)
    # re.DOTALL: 让 . 号也能匹配换行符，防止答案跨行时匹配失败
    pattern = r'<(\d+)>(.*?)</\1>'
    
    matches = re.findall(pattern, solution_text, flags=re.DOTALL)
    
    if matches:
        # matches 是一个元组列表，例如 [('1', '答案一'), ('2', '答案二')]
        # 我们只需要取出内容部分 (item[1])，并去除首尾空白
        return [item[1].strip() for item in matches]
    else:
        # 如果没有找到任何标签，说明只有一个子问题，且没有被包裹
        # 直接返回去除首尾空白的整个字符串
        return [solution_text.strip()]

    

def glm_accuracy_reward(completions: list[list[dict[str, str]]], solution: list[str], **kwargs) -> list[float | None]:
    """
    基于 GLM-4.5V 的数学准确率奖励函数。
    接口签名与 trl.rewards.accuracy_reward 保持完全一致。

    Args:
        completions: 模型的生成结果，格式为 list[list[dict]] (Chat format)
        solution: 标准答案列表 list[str]
        **kwargs: 包含 'prompts' 等其他信息
    """
    # 1. 提取生成内容的纯文本
    # completions 的结构是 [[{'role': 'assistant', 'content': '...'}], ...]
    # 我们假设最后一个 message 是模型的回答
    # print(f"Number of completions: {len(completions)}")
    # print(f"Number of solutions: {len(solution)}")

    contents = [completion[-1]["content"] for completion in completions]
    # print(f"First completion content:\n{contents[0]}\n")
    
    # 2. 尝试从 kwargs 中获取 Prompts (题目)
    # GRPOTrainer 通常会在 kwargs 中传递 'prompts'
    raw_prompts = kwargs.get("prompts", [None] * len(contents))
    # 【新增步骤】：清洗 Prompts，提取纯文本
    # 这样 prompts_text 列表里就全是干净的题目字符串了
    prompts = [extract_prompt_text(p) for p in raw_prompts]
    # print(f"Number of prompts extracted: {len(prompts)}")
    # print(f"Using prompts[0]: {prompts[0]}\n")

    solution = [parse_standard_solution(s) for s in solution] 
    # print(f"standard_solutions: {solution}\n")
    # input("Press Enter to continue...")

    # 3. 并行调用 GLM 进行判分
    results = []
    # max_workers 建议设为 8-16，根据您的 API 限流情况调整
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        # 提交任务
        future_to_idx = {
            executor.submit(call_glm_judge_zai, p, c, s): i
            for i, (p, c, s) in enumerate(zip(prompts, contents, solution))
        }
        
        # 初始化结果
        results = [0.0] * len(contents)
        
        # 收集结果
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                score = future.result()
                results[idx] = score
            except Exception as e:
                print(f"Reward Calculation Error at index {idx}: {e}")
                results[idx] = 0.0 # 异常时判错，保证训练不中断
                
    return results

def extraction(example):
    solution_text_parts = []
    
    # 从 solution_interleave 中提取纯文本，忽略中间步骤的图片
    if example.get('solution_interleave'):
        for item in example['solution_interleave']:
            if item.get('type') == 'text':
                solution_text_parts.append(item['content'])
    
    solution_full_text = "\n".join(solution_text_parts)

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
    
    return {
        "problem": example['problem'],
        "completion": assistant_response,
        "solution": example['answer'],
    }

def analyze_output(output):
    # 1. 获取所有数据
    prompts = output['problem']
    print(f"prompts[0]: {prompts[0]}\n")
    completions = output['completion']
    completions = [exact_answer(c) for c in completions]
    print(f"First cleaned completion:\n{completions[0]}\n") 
    solutions = output['solution']
    solutions = [parse_standard_solution(s) for s in solutions] 
    print(f"First standard solution:\n{solutions[0]}\n")
    input("Press Enter to continue...")

    
    # 初始化结果
    scores = [0.0] * len(solutions)
    weighted_scores = [0.0] * len(solutions)

    with concurrent.futures.ThreadPoolExecutor(max_workers=48) as executor:
        future_to_idx = {}
        
        # 1. 遍历并提交任务 (将字典推导式改为循环)
        for i, (p, c, s) in enumerate(zip(prompts, completions, solutions)):
            # === 修改点：判断 c 是否为空 ===
            if not c:  # Python中空字符串、None、空列表都会被判为False
                print(f"Index {i}: Completion is empty, skipping evaluation.") # 可选：打印日志
                continue  # 跳过本次循环，不提交任务
            
            # 只有 c 不为空时才提交
            future = executor.submit(call_glm_judge_zai, p, c, s)
            future_to_idx[future] = i

        # 2. 收集结果
        # 注意：total 应该是 len(future_to_idx)，即实际提交的任务数，而不是 len(prompts)
        for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=len(future_to_idx), desc="Evaluating"):
            idx = future_to_idx[future]
            try:
                score, weighted_score = future.result()
                scores[idx] = score
                weighted_scores[idx] = weighted_score
            except Exception as e:
                print(f"Reward Calculation Error at index {idx}: {e}")
                scores[idx] = 0.0 # 异常时判错，保证训练不中断
                weighted_scores[idx] = 0.0

    # 4. 计算最终准确率
    if len(scores) > 0:
        accuracy = sum(scores) / len(scores)
        print(f"Completed Accuracy: {accuracy:.4f}")
    else:
        print("No results generated.")

    if len(weighted_scores) > 0:
        weighted_accuracy = sum(weighted_scores) / len(weighted_scores)
        print(f"Completed Weighted Accuracy: {weighted_accuracy:.4f}")
    else:
        print("No results generated.")

def exact_answer(text):
#     # 正则解释：
#     # (?s)                  : 开启 DOTALL 模式，让点号(.)匹配换行符
#     # <(analysis|think)>    : 匹配 <analysis> 或 <think> 开头
#     # .*?                   : 非贪婪匹配中间的所有内容
#     # </\1>                 : 匹配对应的闭合标签（\1 引用了前面的 analysis 或 think）
#     # |                     : 或者
#     # </?answer>            : 匹配 <answer> 或 </answer> 标签本身
    
#     pattern = r"(?s)<(analysis|think)>.*?</\1>|</?answer>"
    
#     # 将匹配到的内容替换为空字符串
#     cleaned_text = re.sub(pattern, "", text)
    
#     # 去除首尾可能残留的多余空白（可选）
#     return cleaned_text.strip()

    pattern = r"</think>(.*)"
    
    match = re.search(pattern, text, re.DOTALL)
    
    if match:
        # match.group(1) 获取括号 (.*) 中捕获的内容
        # .strip() 用于去除回答开头和结尾可能存在的多余空白字符（可选）
        return match.group(1).strip()
    else:
        # 如果没有匹配到（即没有 </think> 标签），返回空字符串
        return ""

def subset_result_statics():
    output_files = ""
    output = load_dataset("json", data_files=output_files, split="train")

    subset = ['Solid_Geometry']  # Solid_Geometry Analytic_Geometry
    dataset = load_and_merge_from_disk(BASE_DIR, subset, split_name='test')


    print(f"dataset size:{len(dataset)}")
    problems = dataset['problem']

    output = output.filter(lambda x: x['prompt'] in problems, num_proc=32)
    print(f"output size:{len(output)}")

    score = sum(output['score']) / len(dataset)
    weighted_score = sum(output['weighted_score']) / len(dataset)
    print(f"Subset:, Accuracy: {score:.4f}, Weighted Accuracy: {weighted_score:.4f}")


    pass

if __name__ == "__main__":
    
    output_files = ""
    output = load_dataset("json", data_files=output_files, split="train")

    analyze_output(output)
    pass
