import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from prepare_sft import load

MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT = "/content/drive/MyDrive/ticket-triage/adapter_v1"

bnb = BitsAndBytesConfig( 
    load_in_4bits=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules="all-linear",
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

ds = Dataset.from_list(load("data/train.jsonl")).train_test_split(test_size=0.1, seed=42)


cfg = SFTConfig(
    output_dir=OUT,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,     # batch فعلي = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=True,
    gradient_checkpointing=True,
    logging_steps=5,
    eval_strategy="epoch",
    save_strategy="epoch",
    max_length=512,
    report_to="none",
)

trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds["train"],
                     eval_dataset=ds["test"], peft_config=lora, processing_class=tok)
trainer.train()
trainer.save_model(OUT)