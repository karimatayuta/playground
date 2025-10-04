from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load model and tokenizer
model_id = "LiquidAI/LFM2-350M-Extract"
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map={"": "mps"},
    dtype=torch.float16
#    attn_implementation="flash_attention_2" <- uncomment on compatible GPU
)
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Generate answer
system_prompt = """
### 指示
次の文章を読み込んで、どこに住んでいるかを答えてください。
### JSON出力フォーマット
住所：
"""
user_prompt = "私の住んでいる街は椎名町です。"
input_ids = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ],
    add_generation_prompt=True,
    return_tensors="pt",
    tokenize=True,
).to(model.device)

output = model.generate(
    input_ids,
    do_sample=True,
    temperature=0.1,
    min_p=0.15,
    repetition_penalty=1.05,
    max_new_tokens=128,
)

print(tokenizer.decode(output[0], skip_special_tokens=False))

# <|startoftext|><|im_start|>user
# What is C. elegans?<|im_end|>
# <|im_start|>assistant
# C. elegans, also known as Caenorhabditis elegans, is a small, free-living
# nematode worm (roundworm) that belongs to the phylum Nematoda.
