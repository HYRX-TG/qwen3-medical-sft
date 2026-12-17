from modelscope import snapshot_download, AutoTokenizer
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForSeq2Seq
import torch
import os

# 模型缓存统一放项目根目录下的 models/（相对脚本位置）
script_path = os.path.dirname(os.path.abspath(__file__))
root_path = os.path.dirname(script_path)
cache_path = os.path.join(root_path, "models")

# 在modelscope上下载Qwen模型到本地目录下
model_dir = snapshot_download("Qwen/Qwen3-0.6B", cache_dir=cache_path, revision="master")




# Transformers加载模型权重
tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", dtype=torch.bfloat16)