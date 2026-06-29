import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ====================== 加载微调后的模型 ======================
# tokenizer 从原始模型目录加载（文件完整）
tokenizer = AutoTokenizer.from_pretrained(
    r"D:\BaiduNetdiskDownload\一期课\Week9-LLM训练与架构解析\models\Qwen\Qwen3-0___6B",
    trust_remote_code=True
)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 模型权重从训练输出的最后一个检查点加载（请根据实际目录名修改数字）
model = AutoModelForCausalLM.from_pretrained(
    "./output/Qwen3-0.6B/checkpoint-1600",   # 替换成你的最新 checkpoint
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
print("模型加载完成！输入 'quit' 退出对话。")

# ====================== 对话函数 ======================
def generate_response(messages):
    """根据完整的对话历史生成助手回答"""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=4096,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            top_k=50,
        )
    response = tokenizer.decode(
        outputs[0][len(inputs.input_ids[0]):],
        skip_special_tokens=True
    )
    return response

# ====================== 主循环 ======================
messages = [
    {"role": "system", "content": "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。"}
]

while True:
    user_input = input("\n你: ")
    if user_input.lower() == "quit":
        print("对话结束，感谢使用！")
        break
    messages.append({"role": "user", "content": user_input})
    assistant_response = generate_response(messages)
    print(f"助手: {assistant_response}")
    messages.append({"role": "assistant", "content": assistant_response})