# import torch
# from transformers import AutoModelForCausalLM, AutoTokenizer
#
# def predict(messages, model, tokenizer):
#     if torch.backends.mps.is_available():
#         device = "mps"
#     elif torch.cuda.is_available():
#         device = "cuda"
#     else:
#         device = "cpu"
#
#     text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
#     model_inputs = tokenizer([text], return_tensors="pt").to(device)
#
#     generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=512)
#     generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
#     response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
#
#     return response
#
#
# # 加载原下载路径的tokenizer和model
# # 使用实际下载的目录名，并根据设备选择合适的dtype
# model_dir = r"D:\BaiduNetdiskDownload\一期课\Week9-LLM训练与架构解析\output\Qwen3-0.6B\checkpoint-1600"
# if torch.cuda.is_available():
#     load_dtype = torch.float16
# else:
#     load_dtype = torch.float32
#
# tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", torch_dtype=load_dtype)
#
# test_texts = {
#     'instruction': "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。",
#     'input': "医生，我最近被诊断为糖尿病，听说碳水化合物的选择很重要，我应该选择什么样的碳水化合物呢？"
# }
#
# instruction = test_texts['instruction']
# input_value = test_texts['input']
#
# messages = [
#     {"role": "system", "content": f"{instruction}"},
#     {"role": "user", "content": f"{input_value}"}
# ]
#
# response = predict(messages, model, tokenizer)
# print(response)
#

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def predict(messages, model, tokenizer, max_new_tokens=1024):
    """根据对话历史生成回答"""
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(device)

    generated_ids = model.generate(
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.2,
        no_repeat_ngram_size=3,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
        top_k=50,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response


def load_model(model_dir):
    """加载模型和分词器"""
    if torch.cuda.is_available():
        load_dtype = torch.float16
    else:
        load_dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        device_map="auto",
        torch_dtype=load_dtype,
        trust_remote_code=True,
    )
    return model, tokenizer


def run_single_test(model, tokenizer):
    """单次测试（保持原有的测试方式）"""
    test_texts = {
        'instruction': "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。",
        'input': "医生，我最近被诊断为糖尿病，听说碳水化合物的选择很重要，我应该选择什么样的碳水化合物呢？"
    }
    messages = [
        {"role": "system", "content": test_texts['instruction']},
        {"role": "user", "content": test_texts['input']},
    ]
    print(f"用户问题: {test_texts['input']}")
    response = predict(messages, model, tokenizer)
    print(f"助手回答:\n{response}")


def run_batch_test(model, tokenizer, questions_file=None):
    """批量测试问题集"""
    # 默认读取项目根目录下 data/ 的示例问题集
    if questions_file is None:
        _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        questions_file = os.path.join(_root, "data", "sample_questions.json")
    # 读取问题集
    with open(questions_file, "r", encoding="utf-8") as f:
        questions = json.load(f)

    system_prompt = "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。"
    results = []

    for i, item in enumerate(questions, 1):
        print(f"\n{'='*60}")
        print(f"正在处理第 {i}/{len(questions)} 个问题: {item['scenario']}")
        print(f"问题: {item['question']}")

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item['question']},
        ]

        max_tokens = item.get("max_tokens", 2048)
        response = predict(messages, model, tokenizer, max_new_tokens=max_tokens)

        print(f"回答 (前200字): {response[:200]}...")
        results.append({
            "id": i,
            "scenario": item["scenario"],
            "question": item["question"],
            "answer": response,
        })

    # 保存结果到文件
    output_file = "batch_test_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n批量测试完成！结果已保存到 {output_file}")
    return results


if __name__ == "__main__":
    # 模型路径（修改为你的实际检查点）
    model_dir = r"D:\BaiduNetdiskDownload\一期课\Week9-LLM训练与架构解析\output\Qwen3-0.6B\checkpoint-1600"

    print("正在加载模型...")
    model, tokenizer = load_model(model_dir)
    print("模型加载完成！")

    # 选择测试模式
    print("\n请选择测试模式:")
    print("1. 单次测试 (默认)")
    print("2. 批量测试 (使用 sample_questions.json)")
    choice = input("请输入选项 (1/2): ").strip()

    if choice == "2":
        run_batch_test(model, tokenizer)
    else:
        run_single_test(model, tokenizer)