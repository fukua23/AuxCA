import json
import os
import concurrent.futures
from zai import ZhipuAiClient
from openai import OpenAI
import re

import threading
import queue

# # 全局队列
log_queue = queue.Queue()

# # 获取当前进程 ID
pid = os.getpid()

output_dir = ""
os.makedirs(output_dir, exist_ok=True)
LOG_FILE = os.path.join(output_dir, f"training_logs_rank_{pid}.jsonl")

def logger_worker():
    while True:
        item = log_queue.get()
        if item is None: break
        # 使用动态生成的 LOG_FILE
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush() # 建议加上 flush，防止断电丢失
        log_queue.task_done()

# # 在主程序启动时开启日志线程
t = threading.Thread(target=logger_worker, daemon=True)
t.start()

# 初始化客户端
# ZHIPU_API_KEY = ""
# client = ZhipuAiClient(api_key=ZHIPU_API_KEY)

DEEPSEEK_API_KEY = ""

# ANY_WHERE_API_KEY = ""

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com",
    # base_url="https://api.chatanywhere.tech/v1"
)

# judge_client = OpenAI(
#     base_url="http://localhost:8003/v1", 
#     api_key="EMPTY"
# )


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
    # print(f"Input Data for GLM Judge:\n{input_data}\n")
    # input("Press Enter to continue...")

    judge_content = (
        "You are an expert mathematics teacher and a precise data evaluator.\n"
        "Your task is to analyze a given math problem, compare a predicted solution against a ground truth answer, and determine if the prediction is correct.\n"
        "Additionally, you need to assess whether the predicted solution relies on visual cues or supplementary elements present in the image but not explicitly specified in the problem text.\n\n"

        "**INPUT FORMAT:**\n"
        "You will be provided with a JSON string containing the following fields:\n"
        "- `question_text`: The full text of the mathematical problem.\n"
        "- `gt_answers`: A LIST of the final answers' strings (e.g., [\"5 cm\", \"10 cm\"]). Each element is the correct, final answer for a specific sub-question. This is the gold standard and no additional extraction is required.\n"
        "- `prediction_solution`: The full solution text from the model, from which you must extract the final answer(s).\n\n"

        "**TASK & OUTPUT REQUIREMENTS:**\n"
        "Your output must be a single, valid JSON object.\n"
        "The process involves three main steps: **Answer Parsing**, **Correctness Judgment**, and **Auxiliary Element Detection**.\n"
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

        "### **Step 3: Detection of Pre-drawn Auxiliary Elements**\n\n"
        "The input image for this problem contains pre-drawn auxiliary elements (i.e., additional visual elements not explicitly mentioned in the problem description, such as points, lines, circles, etc.), intended to assist in solving the problem.\n"
        "Analyze the reasoning process of `prediction_solution` to determine whether it utilizes any pre-drawn auxiliary elements visible in the image.\n"
        "Since the image cannot be viewed, **infer from the text**:\n"
        "- Does the solution reference additional visual elements not explicitly mentioned in the problem description, such as points, lines, circles, etc.?\n"
        "- Does the solution rely on specific geometric relationships (e.g., similar triangles or the Pythagorean theorem) that require constructions implied by the image but not explicitly stated in `question_text`?\n"
        "- **Evaluation Criteria:** Set `using_auxiliary` to `true` if the solution explicitly references these auxiliary elements or their derived geometric properties not mentioned in the problem text. Otherwise, set it to `false`.\n"
        "---\n\n"

        "**Final JSON Output Structure:**\n"
        "Your entire response must be a single, valid JSON object matching the schema below. Do not include any text outside of this JSON object.\n"
        "```json\n"
        "{{\n"
        "  \"using_auxiliary\": true/false,\n"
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
        response = client.chat.completions.create(
            model="glm-4.6",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "text", "text": judge_content}]
                }
            ],
            thinking={"type": "disabled"}, 
            temperature=0.01,
            # 【关键修改】：增加 max_tokens 以允许模型输出分析过程
            max_tokens=2048,  
            # 【可选】：强制 JSON 模式（如果 zai 库支持的话，不支持也没关系，Prompt里已经强调了）
            response_format={"type": "json_object"} 
        )
        # print(f"GLM Judge Raw Response:\n{response}\n")
        
        clean_text = response.choices[0].message.content.strip()
        # print(f"GLM Judge Response Content:\n{clean_text}\n")
        # input("Press Enter to continue...")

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
            # print(f"Extracted correctness list: {correctness_list}\n")

            using_aux = data.get("using_auxiliary", False) # 默认为 False 防报错
            # print(f"Using Auxiliary Elements: {using_aux}\n")

            if not correctness_list:
                print("警告: correctness 列表为空")
                return 0.0

            # --- 判分策略 (二选一) ---

            # 策略 A: 严格模式 (Strict Mode)
            # 只有当所有子问题都为 True 时，才算 1.0 分，否则 0.0 分
            # final_score = 1.0 if all(correctness_list) else 0.0

            # 策略 B: 部分给分模式 (Partial Credit)
            # 比如 3 个小问对了 2 个，得 0.66 分
            final_score = sum(correctness_list) / len(correctness_list)

            # 给使用了辅助元素且做对的样本额外加分 (Reward Shaping)
            if using_aux and final_score == 1.0:
                final_score += 0.2
                print("使用了辅助元素，且全部正确，额外加分 0.2")

            log_data = {
                "prompt": prompt_text,
                "completion": completion_text,
                "gt": standard_solution,
                "correctness": correctness_list,
                "score": final_score
            }
            log_queue.put(log_data) # 瞬间完成，不阻塞训练

            return final_score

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

    standard_solutions = [parse_standard_solution(s) for s in solution] 
    # print(f"standard_solutions: {standard_solutions}\n")
    # input("Press Enter to continue...")

    # 3. 并行调用 GLM 进行判分
    results = []
    # max_workers 建议设为 8-16，根据您的 API 限流情况调整
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        # 提交任务
        future_to_idx = {
            executor.submit(call_glm_judge_zai, p, c, s): i
            for i, (p, c, s) in enumerate(zip(prompts, contents, standard_solutions))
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


if __name__ == "__main__":
    from data_load import load_and_merge_from_disk
    DATA_DIR = ""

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

    dataset = load_and_merge_from_disk(DATA_DIR, SUBSETS, split_name='train').select(range(6))
    # dataset = dataset.select(range(8000))  # 仅用前 8000 条做示例，实际可用全部数据

    # 应用数据格式转换
    dataset = dataset.map(extraction,
        num_proc=32,
        remove_columns=dataset.column_names
    )
    

    prompts = []
    completions = []
    solutions = []
    for d in dataset:
        prompts.append( [{"role": "user", "content": d['problem']}],)
        completions.append([{"role": "assistant", "content": d['completion']}])
        solutions.append(d['solution'])

    # print(f"prompts[0]: {prompts[0]}\n")    
    # print(f"completions[0]: {completions[0]}\n")
    # print(f"solutions[0]: {solutions[0]}\n")
    # test_completions = [
    #     [{"role": "assistant", "content": "<think>Since all angles are formed by intersecting lines parallel to each other, each angle can be analyzed in terms of the sum of adjacent angles. The sum of all internal angles must be 360 degrees.</think>\nTherefore, the final answer is \\boxed{\\angle A + \\angle C + \\angle P = 360^\\circ}"}],
    #     [{"role": "assistant", "content": "<think>Considering the orthographic views, the solid appears to be a right square pyramid. The base is a square with side length 1, and the height of the pyramid can be derived from the isosceles right triangle views.</think>\nTherefore, the final answer is \\boxed{2}"}],
    #     [{"role": "assistant", "content": "<think>Part (1): With $a=-2$, we have $h(x)=\\ln x-\\big(-\\tfrac{1}{2}\\cdot2\\,x^{2}+bx\\big)=\\ln x+x^{2}-bx$ for $x>0$. For $h(x)$ to be increasing on $(0,+\\infty)$, require $h'(x)=\\tfrac{1}{x}+2x-b\\ge 0$ for all $x>0$. Thus $b\\le \\tfrac{1}{x}+2x$ for all $x>0$. The minimum of $\\tfrac{1}{x}+2x$ on $(0,+\\infty)$ occurs when $\\tfrac{d}{dx}\\big(\\tfrac{1}{x}+2x\\big)=-\\tfrac{1}{x^{2}}+2=0$, i.e., $x=\\tfrac{1}{\\sqrt{2}}$. The minimum value is $\\tfrac{1}{x}+2x\\big|_{x=1/\\sqrt{2}}=\\sqrt{2}+\\sqrt{2}=2\\sqrt{2}$. Hence $b\\le 2\\sqrt{2}$.\n\nPart (2): With $a=2$ and $b=1$, $g(x)=x^{2}+x$. Then the function is $y=g(x)-2f(x)-x^{2}-k=x-2\\ln x-k$. Having exactly two distinct zeros on $[1,3]$ means the horizontal line $y=k$ intersects $\\varphi(x)=x-2\\ln x$ at exactly two points in $[1,3]$.\nConsider $\\varphi(x)=x-2\\ln x$ on $[1,3]$. Compute $\\varphi'(x)=1-\\tfrac{2}{x}$, so $\\varphi'(x)<0$ on $[1,2)$ and $\\varphi'(x)>0$ on $(2,3]$. Therefore, $\\varphi$ decreases on $[1,2]$ and increases on $(2,3]$, attaining its unique minimum at $x=2$.\nEvaluate key values: $\\varphi(2)=2-2\\ln 2$, $\\varphi(1)=1$, and $\\varphi(3)=3-2\\ln 3$. Since $\\varphi(1)>\\varphi(3)$, the range of $\\varphi$ on $[1,3]$ is $[\\varphi(2),\\,\\varphi(1)]$ on $[1,2]$ and $[\\varphi(2),\\,\\varphi(3)]$ on $[2,3]$, with global minimum $\\varphi(2)$ and right-end value $\\varphi(3)$.\nTo have exactly two intersections with the horizontal line $y=k$ on $[1,3]$, $k$ must be strictly above the minimum and not exceed the right-side endpoint value, i.e., $\\varphi(2)<k\\le \\varphi(3)$, which is $2-2\\ln 2<k\\le 3-2\\ln 3$. </think> Thus, the answers are $b\\le 2\\sqrt{2}$ and $2-2\\ln 2<k\\le 3-2\\ln 3$.\n\n\\boxed{<1>b\\le 2\\sqrt{2}</1><2>2-2\\ln 2<k\\le 3-2\\ln 5</2>}"}]
    # ]
    # test_solutions = [
    #     r"\\angle A + \\angle C + \\angle P = 360^\\circ", r"2",
    #     r"<1>b\le 2\sqrt{2}</1><2>2-2\ln 2<k\le 3-2\ln 3</2>"
    # ]

    # prompts.append( [{"role": "user", "content": dataset[0]['problem']}],)
    # completions.append(test_completions[1])
    # solutions.append(dataset[0]['solution'])

    # print(len(test_completions), len(test_solutions))
    rewards = glm_accuracy_reward(completions, solutions, prompts=prompts)
    print(f"Test Rewards: {rewards}")
    # # call_glm_judge_zai("prompt_text","completion_text","standard_solution")

    count = 0
    for idx, reward in enumerate(rewards):
        # 判断分数是否为 1 (兼容 1.0 和 1)
        if reward == 1:
            count += 1
            # 获取模型生成的具体文本
            # 注意：你的 completions 结构是List[List[Dict]]，即 [[{'role':..., 'content':...}], ...]
            # 所以需要用 completions[idx][0]['content'] 来提取
            content = completions[idx][0]['content']
            
            print(f"\n[Sample Index: {idx}] ----------------------------------------")
            print(f"✅ Reward: {reward}")
            print(f"📝 GT Solution: {solutions[idx]}")
            print(f"🤖 Model Completion:\n{content}")
            
            # 可选：简单高亮一下敏感词，帮你快速定位
            aux_keywords = ["auxiliary", "construct", "draw", "extend", "line", "connect", "辅助线", "延长", "连接", "作"]
            found = [kw for kw in aux_keywords if kw in content.lower()]
            if found:
                print(f"⚠️  [Alert] Found potential auxiliary keywords: {found}")
    
    print(f"\nTotal samples with Reward=1: {count}")

     # 简单测试
    # # 测试场景 1: 单个子问题 (没有标签包裹)
    # case_single = "12\\sqrt{3}"
    # print(f"场景1 (单问题): {parse_standard_solution(case_single)}")
    # # 预期: ['12\\sqrt{3}']

    # # 测试场景 2: 多个子问题 (标准格式)
    # case_multi = "<1>(0,\infty)\text{ for }0<a\le2;\ (0,\tfrac{a-\sqrt{a^2-4}}{2})\cup(\tfrac{a+\sqrt{a^2-4}}{2},\infty)\text{ for }a>2</1><2>(0,e^{-1});\ x_1+x_2\text{ decreases as }a\text{ increases}</2>"
    # print(f"场景2 (多问题): {parse_standard_solution(case_multi)}")
    # # 预期: ['\\frac{1}{2}', '15', 'x=5']

    # # 测试场景 3: 包含换行符的情况
    # case_multiline = """<1>
    # Step 1 result
    # </1>
    # <2>Step 2 result</2>"""
    # print(f"场景3 (带换行): {parse_standard_solution(case_multiline)}")
    # # 预期: ['Step 1 result', 'Step 2 result']

    # # 测试场景 4: 只有一个标签的情况 (逻辑上视为多问题列表中的唯一元素)
    # # 虽然题目说单问题不包裹，但代码应具备鲁棒性处理这种情况
    # case_single_tagged = "<1>Only One Tagged</1>"
    # print(f"场景4 (被包裹的单问题): {parse_standard_solution(case_single_tagged)}")
    # # 预期: ['Only One Tagged']


    
    # judge_content = (
    #     "You are an expert mathematics teacher and a precise data evaluator. Your task is to analyze a given math problem, compare a predicted solution against a ground truth answer, and determine if the prediction is correct.\n"
    #     "Additionally, you need to assess whether the predicted solution relies on visual cues or supplementary elements present in the image but not explicitly specified in the problem text.\n\n" 
    #     "INPUT FORMAT:\n"
    #     "You will be provided with a JSON string containing the following fields:\n"
    #     " • question_text: The full text of the mathematical problem.\n"
    #     " • gt_answers: A LIST of the final answers' strings (e.g., [\"5 cm\", \"10 cm\"]). Each element is the correct, final answer for a specific sub-question. This is the gold standard and no additional extraction is required.\n"
    #     " • prediction_solution: The full solution text from the model, from which you must extract the final answer(s).\n\n"
    #     "TASK & OUTPUT REQUIREMENTS:\n"
    #     "Your output must be a single, valid JSON object. The process involves two main steps: Answer Parsing and Extraction and Correctness Judgment.\n\n"
    #     "Step 1: Answer Parsing and Extraction\n"
    #     "Your task is to create a list of predicted answers (named pred_answers) based on the given “prediction_solution”. This list must match the provided list of correct answers (gt_answers) exactly.\n"
    #     "Parsing and Extraction Rules:\n"
    #     " • Your primary task is to extract the final answer(s) from the prediction_solution text to create the pred_answers list.\n"
    #     " • IMPORTANT: The answers to different sub-questions may appear in different places within the prediction_solution, not necessarily grouped together at the end. You must treat this as a matching task.\n"
    #     " • For each part of the gt_answers list, you must scan the entire prediction_solution to find the corresponding predicted answer. Look for explicit labels (e.g., \"(1)\", \"Part A\"), final conclusions, boxed answers (e.g., \\boxed{...}), or statements that directly answer a part of the original question.\n"
    #     " • The final pred_answers list must have the exact same length as the gt_answers list.\n"
    #     " • For each sub-question, if you cannot find a corresponding answer in theprediction_solution, you must use null as a placeholder in that position. This rule is critical and applies in all cases where an answer is missing, including when theprediction_solution appears incomplete or is truncated before all sub-questions are addressed.\n"
    #     "CRITICAL RULE: The final gt_answers and pred_answers lists must be of equal length. The number of parts in the ground_truth_answer dictates the required length for both lists.\n\n"
    #     "Step 2: Correctness Judgment\n"
    #     "Your second task is to compare the pred_answers list against the gt_answers list, element by element.\n"
    #     "Judgment Rules:\n"
    #     " • Numerical Equivalence: Treat numbers as correct if they are mathematically equivalent (e.g., 5, 5.0, 10/2). Allow for minor floating-point rounding differences."
    #     " • Textual Equivalence: For text answers, judge based on semantic meaning, not exact matching. Ignore case, whitespace, and phrasing differences (e.g., \"CB is parallel to PD\" is equivalent to \"Line CB || Line PD\").\n"
    #     " • Generate Correctness List: Create a boolean list named correctness. The i-th element is True if the i-th predicted answer is correct, False otherwise. This list must have the same length as the answer lists.\n\n"
    #     "Step 3: Detection of Pre-drawn Auxiliary Elements\n"
    #     "The input image for this problem contains pre-drawn auxiliary elements (i.e., additional visual elements not explicitly mentioned in the problem description, such as points, lines, circles, etc.), intended to assist in solving the problem.\n"
    #     "Analyze the reasoning process of `prediction_solution` to determine whether it utilizes any pre-drawn auxiliary elements visible in the image.\n"
    #     "Since the image cannot be viewed, infer from the text: \n"
    #     " • Does the solution reference additional visual elements not explicitly mentioned in the problem description, such as points, lines, circles, etc.?\n"
    #     " • Does the solution rely on specific geometric relationships (e.g., similar triangles or the Pythagorean theorem) that require constructions implied by the image but not explicitly stated in `question_text`?\n"
    #     " • Evaluation Criteria: Set `using_auxiliary` to True if the solution explicitly references these auxiliary elements or their derived geometric properties. Set to False if the solution relies solely on fundamental definitions without mentioning specific auxiliary elements. \n\n"
    #     "Final JSON Output Structure:\n"
    #     "Your entire response must be a single, valid JSON object matching the schema below. Do not include any text outside of this JSON object.\n"
    #     "{ \"using_auxiliary\": True/False, \"correctness\": [ True/False, ... ] }\n\n"
    #     # "{ \"analysis\": \"A brief step-by-step explanation...\", \"gt_answers\": [ \"string\", ... ], \"pred_answers\": [ \"string or null\", ... ], \"correctness\": [ True/False, ... ] }\n\n"
    #     f"INPUT DATA: {input_data}"
    # )


# print(f"Judge Prompt:\n {judge_content}\n")
    # input("Press Enter to continue...")

    # judge_content = (
    #     "You are an expert mathematics evaluator specializing in multimodal reasoning. Your task is to verify if the student's predicted solution matches the ground truth answer based on the provided question.\n\n"
    #     "INPUT DATA:\n"
    #     "You will be provided with:\n"
    #     "1. question_text: The problem description (often includes options A, B, C, D for multiple-choice questions).\n"
    #     "2. ground_truth_answer: The correct answer (can be a value, an expression, or an option letter like 'A').\n"
    #     "3. prediction_solution: The model's full reasoning and answer.\n\n"
    #     "JUDGMENT RULES (CRITICAL):\n"
    #     "1. **Multiple Choice (MCQ) Handling**:\n"
    #     "   - If ground_truth_answer is a single letter (e.g., 'C') and the question_text lists options (e.g., 'A: 10, B: 20, C: 30'):\n"
    #     "     - The prediction is CORRECT if it outputs the letter 'C'.\n"
    #     "     - The prediction is ALSO CORRECT if it outputs the value '30' (the content of option C), even without the letter.\n"
    #     "   - **Rejection**: If the model picks a different letter or a value corresponding to a different letter, mark as FALSE.\n\n"
    #     "2. **Mathematical Equivalence**:\n"
    #     "   - Numerical: 0.5 == 1/2, 1000 == 1k, 1.0 == 1. Ignore minor float rounding (e.g., 3.14 vs 3.1416).\n"
    #     "   - LaTeX/Symbolic: '\\frac{1}{2}' == '1/2', 'x=5' == '5' (if asked for x), '10 cm' == '10'.\n"
    #     "   - Coordinates/Tuples: (1, 2) must match exactly, order matters unless specified otherwise.\n\n"
    #     "3. **Extraction Logic**:\n"
    #     "   - Ignore the reasoning process (<think>...</think>). Focus on the FINAL answer.\n"
    #     "   - Look for boxed answers (\\boxed{...}) or phrases like 'The answer is...'.\n"
    #     "   - If multiple answers are detected, use the last one.\n\n"
    #     "4. **Multi-part Answers**:\n"
    #     "   - If the ground truth has multiple parts (e.g., 'x=1, y=2' or '<1>5</1><2>10</2>'), the prediction MUST contain all parts correctly to be True.\n\n"
    #     "OUTPUT FORMAT:\n"
    #     "Provide a single JSON object (no markdown, no other text):\n"
    #     "{\n"
    #     "  \"analysis\": \"Briefly explain if the extracted prediction matches the ground truth (e.g., 'GT is C (30), pred is 30, so Correct').\",\n"
    #     "  \"pred_answers\": [\"Extracted Answer string\"],\n"
    #     "  \"correctness\": [True] or [False]\n"
    #     "}\n\n"
    #     f"INPUT DATA: {input_data}"
    # )
    # print(f"Judge Prompt:\n {judge_content}\n")

# judge_content = (
#     "你是一个严格的数学阅卷老师。请判断【学生回答】是否与【标准答案】在数学上一致。\n"
#     "请注意以下判分规则：\n"
#     "1. **数值等价**：格式不同但数值相同视为正确（例如：1/2 和 0.5，x=1 和 1）。\n"
#     "2. **多子问题**：如果题目包含多个子问题（如 <1>...<2>...），必须所有子问题都对才算对。\n"
#     "3. **关键提取**：学生回答可能包含 <think> 过程，请重点检查 \\boxed{} 内的最终答案。\n"
#     "4. **输出限制**：仅输出 'True' (正确) 或 'False' (错误)，不要输出任何其他内容。\n\n"
#     f"{prompt_part}"
#     f"--- 标准答案 ---\n{standard_solution}\n\n"
#     f"--- 学生回答 ---\n{completion_text}\n\n"
#     "判分结果 (True/False)："
# )

# judge_content = (
#     "你是一位严谨的数学阅卷专家和数据评估员。你的任务是基于题目、标准答案和学生回答，评估学生最终得分。\n\n"
#     "### 任务流程\n"
#     "**步骤 1：解析标准答案 (Ground Truth Parsing)**\n"
#     "- 检查【标准答案】是否包含多子问题标签（如 <1>...</1>, <2>...</2>）。\n"
#     "- 如果有标签：将每个标签内的内容作为独立的子答案。\n"
#     "- 如果无标签：将整个字符串视为唯一的答案。\n\n"
#     "**步骤 2：提取学生答案 (Prediction Extraction)**\n"
#     "- 在【学生回答】中寻找与标准答案对应的结论。\n"
#     "- 重点关注 \\boxed{...} 内的内容，或明确的结论段落。\n"
#     "- 如果标准答案有 N 个部分，你必须在学生回答中找到对应的 N 个部分。如果学生漏答任意一部分，该部分视为错误。\n\n"
#     "**步骤 3：一致性判定 (Correctness Judgment)**\n"
#     "- **数值等价**：1/2, 0.5, 0.50 视为相等；x=1 与 1 视为相等；允许忽略微小的浮点误差。\n"
#     "- **文本语义**：忽略大小写、空格差异（如 \"Tangent\" == \"tangent\"）。\n"
#     "- **一票否决制**：只有当**所有**子答案都判定为正确时，最终结果才为 True；只要有一个错误或漏答，最终结果即为 False。\n\n"
#     "### 输出格式\n"
#     "请**仅**输出一个 JSON 对象，不要包含 markdown 格式或其他废话：\n"
#     "{\n"
#     "  \"analysis\": \"简要分析每个子问题的提取与对比情况...\",\n"
#     "  \"final_result\": \"True\" 或 \"False\"\n"
#     "}\n\n"
#     f"--- 题目信息 ---\n{prompt_text}\n\n"
#     f"--- 标准答案 ---\n{standard_solution}\n\n"
#     f"--- 学生回答 ---\n{completion_text}"
# )