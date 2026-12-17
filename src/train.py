import json
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,  # 新增早停回调
)
import os
import swanlab

# ====================== SwanLab 登录 ======================
# ！！！请用你自己的真实 API Key 替换下面这行的占位符 ！！！
swanlab.login(api_key="NNlubuCKRBvGeH0BNE5ps")

# ====================== 配置变量 ======================
PROMPT = "你是一个医学专家，你需要根据用户的问题，给出带有思考的回答。"
MAX_LENGTH = 1024          # 适配 12G 显存
NUM_EPOCHS = 3            # 改为 3 轮，提升效果

# ====================== SwanLab 初始化 ======================
swanlab.init(
    project="qwen3-sft-medical",
    config={
        "model": "Qwen3-0.6B",
        "prompt": PROMPT,
        "data_max_length": MAX_LENGTH,
        "num_epochs": NUM_EPOCHS,
    },
)

# ====================== 数据格式转换 ======================
def dataset_jsonl_transfer(origin_path, new_path):
    messages = []
    with open(origin_path, "r", encoding="utf-8") as file:
        for line in file:
            data = json.loads(line)
            input_text = data["question"]
            think = data["think"]
            answer = data["answer"]
            output = f"{think}\n{answer}"
            message = {
                "instruction": PROMPT,
                "input": input_text,
                "output": output,
            }
            messages.append(message)

    with open(new_path, "w", encoding="utf-8") as file:
        for msg in messages:
            file.write(json.dumps(msg, ensure_ascii=False) + "\n")

# ====================== 数据预处理 ======================
def process_func(example):
    instruction = tokenizer(
        f"<|im_start|>system\n{PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{example['input']}<|im_end|>\n"
        f"<|im_start|>assistant\n",
        add_special_tokens=False,
    )
    response = tokenizer(f"{example['output']}", add_special_tokens=False)

    input_ids = instruction["input_ids"] + response["input_ids"]
    attention_mask = instruction["attention_mask"] + response["attention_mask"]
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"]

    if len(input_ids) > MAX_LENGTH:
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

# ====================== 设备选择 ======================
def select_device_and_dtype():
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1, device="cuda")
            return "cuda", torch.bfloat16
        except Exception:
            pass
    return "cpu", torch.float32

# ====================== 预测函数 ======================
def predict(messages, model, tokenizer):
    model_device = next(model.parameters()).device
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    ) #
    model_inputs = tokenizer([text], return_tensors="pt")
    input_ids = model_inputs.input_ids.to(model_device)
    attention_mask = model_inputs.attention_mask.to(model_device)

    generated_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=512,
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
        output_ids[len(input_ids[0]):] for output_ids in generated_ids
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

# ====================== 主程序 ======================
if __name__ == "__main__":
    # ---------- 模型路径 ----------
    model_dir = r"D:\BaiduNetdiskDownload\一期课\Week9-LLM训练与架构解析\models\Qwen\Qwen3-0___6B"

    device, load_dtype = select_device_and_dtype()
    print(f"使用设备: {device}, 精度: {load_dtype}")

    # ---------- 加载分词器和模型 ----------
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir, trust_remote_code=True, use_fast=True
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=load_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    # ---------- 准备数据 ----------
    # 项目根目录 = src/ 的父目录；数据统一放 data/
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(script_dir)
    data_dir = os.path.join(root_dir, "data")
    train_path = os.path.join(data_dir, "train.jsonl")
    val_path = os.path.join(data_dir, "val.jsonl")

    # 转换后的格式文件也写入 data/，避免污染根目录
    train_new = os.path.join(data_dir, "train_format.jsonl")
    val_new = os.path.join(data_dir, "val_format.jsonl")

    if not os.path.exists(train_new):
        dataset_jsonl_transfer(train_path, train_new)
    if not os.path.exists(val_new):
        dataset_jsonl_transfer(val_path, val_new)

    train_df = pd.read_json(train_new, lines=True)
    val_df = pd.read_json(val_new, lines=True)

    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)

    train_dataset = train_ds.map(process_func, remove_columns=train_ds.column_names)
    eval_dataset = val_ds.map(process_func, remove_columns=val_ds.column_names)

    # ---------- 数据整理器 ----------
    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, padding=True, label_pad_token_id=-100
    )

    # ---------- 训练参数（3 轮 + 早停 + 最佳模型） ----------
    args = TrainingArguments(
        output_dir="./output/Qwen3-0.6B",
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        eval_strategy="steps",
        eval_steps=200,                     # 更频繁的验证
        logging_steps=50,
        num_train_epochs=NUM_EPOCHS,
        save_steps=400,
        learning_rate=1e-4,
        save_on_each_node=True,
        gradient_checkpointing=True,
        report_to="swanlab",
        run_name="qwen3-0.6B-epoch3",
        bf16=(device == "cuda"),
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        load_best_model_at_end=True,        # 训练结束后加载最优模型
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],  # 早停
    )

    # ---------- 开始训练 ----------
    print("开始训练（3轮，带早停）...")
    trainer.train()

    # ---------- 快速测试 ----------
    print("\n训练完成，进行预测测试...")
    test_df = val_df.head(3)
    test_text_list = []

    for _, row in test_df.iterrows():
        messages = [
            {"role": "system", "content": row["instruction"]},
            {"role": "user", "content": row["input"]},
        ]
        response = predict(messages, model, tokenizer)
        response_text = f"问题：{row['input']}\n回答：{response}"
        print(response_text)
        test_text_list.append(swanlab.Text(response_text))

    swanlab.log({"test_predictions": test_text_list})
    swanlab.finish()
    print("实验记录已保存至 SwanLab。")