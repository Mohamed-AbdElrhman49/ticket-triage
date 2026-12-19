import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausualLM, BitsAndBytesConfig
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
from prepare_sft import load

MODEL = "Qwen/Qwen2.5-3B-Instruct"
OUT = "/content/drive/MyDrive/ticket-triage/adapter_v1"