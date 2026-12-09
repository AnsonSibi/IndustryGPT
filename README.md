# 🌾 IndustryGPT: AgriGPT, a Farming Assistant Bot

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AnsonSibi/IndustryGPT/blob/main/IndustryGPT_AgriGPT.ipynb)

AgriGPT is an agriculture chatbot built by fine-tuning **Qwen2.5-1.5B-Instruct** on cleaned farming question-answer data, most of it real farmer calls to India's Kisan Call Centre. It uses 4-bit quantization and LoRA adapters (QLoRA) to train on a free Colab T4 GPU, and runs as a Gradio chat app.

AlmaBetter capstone · Anson Sibi · Individual project

| At a glance | |
| --- | --- |
| Industry | Agriculture and Food Production |
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` (Hugging Face) |
| Data | Kisan Call Centre logs + 2 Hugging Face agriculture Q&A sets + 71 hand-written examples |
| Dataset size | ~138,000 raw rows → 7,187 clean Q&A pairs (6,783 train / 233 validation / 171 test) |
| Fine-tuning | QLoRA: 4-bit model + LoRA adapters (r=16), 2 epochs (limit 25) |
| Testing | Before vs after fine-tuning, ROUGE-L on unseen test questions |
| Interface | Gradio `ChatInterface` |
| Hardware | Google Colab, NVIDIA T4 |

## Files
```
IndustryGPT_AgriGPT.ipynb   ← the whole project: data, training, testing, chat app (open in Colab)
data/processed/            ← cleaned dataset used for training (train / val / test)
data/curated/              ← examples I wrote (Indian schemes, off-topic refusals)
data/README.md             ← where the data comes from and how it was cleaned
src/data_prep.py           ← the script that downloads and cleans the raw data
docs/VIDEO_GUIDE.md        ← talking points for the explanation video
```

## How to run
1. Click **Open in Colab** above.
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. Training takes about 30-40 minutes. The trained adapter is saved to Google Drive (`MyDrive/IndustryGPT/agrigpt-adapter`).

To rebuild the dataset from the raw sources: `pip install -r requirements.txt && python src/data_prep.py --download`.

## Limitations
English only, no live weather or market prices, and some call-centre advice may be outdated, so always check pesticide doses against the product label and the local Krishi Vigyan Kendra (KVK).
