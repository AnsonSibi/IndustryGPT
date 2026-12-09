"""
AgriGPT - standalone Gradio app (local machine, Colab, or Hugging Face Space).

    pip install -r requirements.txt
    ADAPTER=models/agrigpt-qwen2.5-1.5b-lora python app.py          # local adapter folder
    ADAPTER=<hf-username>/agrigpt-qwen2.5-1.5b-lora python app.py   # adapter pushed to the HF Hub

Uses 4-bit loading on an NVIDIA GPU, fp16 on Apple Silicon (MPS), fp32 on CPU (slow but works).
"""
import os
import sys

import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import agrigpt as A  # noqa: E402

BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
ADAPTER = os.environ.get("ADAPTER", "models/agrigpt-qwen2.5-1.5b-lora")
KB_CSV = os.environ.get("KB_CSV", "data/processed/agri_qa_clean.csv")


def load_model():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if torch.cuda.is_available():
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0})
    elif torch.backends.mps.is_available():
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16).to("mps")
    else:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    if ADAPTER and (os.path.isdir(ADAPTER) or "/" in ADAPTER):
        model = PeftModel.from_pretrained(model, ADAPTER)
        print("Loaded AgriGPT adapter:", ADAPTER)
    else:
        print("WARNING: no adapter found, running the base model only")
    model.eval()
    return model, tok


if __name__ == "__main__":
    df = pd.read_csv(KB_CSV)
    kb = A.KnowledgeBase.build(df[df["split"] == "train"])
    model, tok = load_model()
    bot = A.AgriBot(model, tok, kb, use_rag=True)
    A.build_ui(bot).launch(share=os.environ.get("SHARE", "0") == "1")
