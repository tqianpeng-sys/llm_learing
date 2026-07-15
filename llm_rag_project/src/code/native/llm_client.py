from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ====================== 1. 路径配置（适配你的文件夹结构） ======================
# 获取当前脚本文件所在目录
CURRENT_FILE_DIR = Path(__file__).parent
# 拼接本地Qwen模型完整路径
MODEL_PATH = CURRENT_FILE_DIR / "../../../models/Qwen1.5-1.8B-Chat"
# 自动规范化路径，消除../相对路径歧义
MODEL_PATH = MODEL_PATH.resolve()
print(f"模型加载路径：{MODEL_PATH}")

# ====================== 2. 加载分词器 & 模型 ======================
# 加载分词器，trust_remote_code 兼容通义千问自定义代码
tokenizer = AutoTokenizer.from_pretrained(
    pretrained_model_name_or_path=MODEL_PATH, trust_remote_code=True
)

# 加载大模型
model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=MODEL_PATH,
    trust_remote_code=True,
    device_map="auto",  # 自动分配GPU/CPU，有显卡自动放GPU
    torch_dtype="auto",  # 自动匹配模型精度（fp16/bf16）
    load_in_4bit=False,  # 无GPU改为True开启4bit量化省内存
    low_cpu_mem_usage=True,  # 降低加载时内存峰值
)


# ====================== 3. 封装对话推理函数 ======================
def chat_with_qwen(
    user_query: str, system_prompt: str = "你是简洁专业的AI助手，简短回答问题"
) -> str:
    # 1. 构造Qwen标准对话消息格式（必须遵循，否则输出乱码）
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
    ]

    # 2. 套用Qwen官方chat模板，生成模型可识别的输入文本
    input_text = tokenizer.apply_chat_template(
        conversation=messages,
        tokenize=False,
        add_generation_prompt=True,  # 末尾追加<|im_start|>assistant 标识，告诉模型开始生成回答
    )

    # 3. 文本转张量，送入模型对应设备
    model_inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    # 4. 模型生成文本
    with torch.no_grad():  # 推理阶段关闭梯度计算，大幅节省显存/内存
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,  # 最大生成输出token长度
            temperature=0.7,  # 随机性，0=完全确定，1=高随机
            top_p=0.8,
            do_sample=True,
            repetition_penalty=1.1,  # 抑制重复话术
        )

    # 5. 只截取模型新生成的内容，去掉输入prompt
    input_token_len = model_inputs["input_ids"].shape[1]
    response_ids = output_ids[0][input_token_len:]

    # 6. token解码为可读中文文本，去除特殊标记
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response


# ====================== 4. 测试入口 ======================
if __name__ == "__main__":
    res = chat_with_qwen(user_query="简单介绍RAG检索增强生成")
    print("Qwen回复：\n", res)
