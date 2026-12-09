# 🌾 IndustryGPT: AgriGPT

**An industry-specific LLM bot for Agriculture & Food Production.** It is built by fine-tuning `Qwen/Qwen2.5-1.5B-Instruct` with QLoRA on cleaned Kisan Call Centre logs and agricultural Q&A, then wrapping it in a retrieval-augmented, domain-guarded Gradio chatbot.

AlmaBetter capstone · Anson Sibi · Individual project · Industry: **Agriculture and Food Production**

## What's inside
```
IndustryGPT/
├── notebooks/IndustryGPT_AgriGPT.ipynb   ← main submission notebook (Colab, T4): data → EDA → fine-tuning → evaluation → live bot
├── notebooks/build_notebook.py           ← regenerates the notebook from src/ (keeps code in one place)
├── src/data_prep.py                      ← data collection & cleaning pipeline
├── src/agrigpt.py                        ← bot core: retrieval, domain guard, prompts, RAFT examples, generation, Gradio UI
├── app.py                                ← run the bot outside Colab (GPU / Apple Silicon / CPU)
├── data/curated/                         ← hand-written India-specific Q&A + guardrail examples
├── data/processed/                       ← final 7,187-pair corpus + train/val/test splits + cleaning funnel
├── data/README.md                        ← data card (sources, licences, cleaning, limitations)
└── docs/VIDEO_GUIDE.md                   ← talking points for the 15-25 min explanation video
```

## Approach in one picture
```
 4 sources (138k rows) ──► cleaning pipeline ──► 7,187 Q&A pairs ──► chat format + RAFT notes + loss masking
                                                        │                              │
                                                        ▼                              ▼
                                      MiniLM knowledge base (train split)   QLoRA fine-tune Qwen2.5-1.5B (T4, 3 epochs)
                                                        │                              │
 farmer question ──► domain guard ──► top-k retrieval ──┴──► prompt ──► AgriGPT (base + LoRA) ──► answer + sources (Gradio)
```

## Run it
1. Upload this folder to Google Drive as `MyDrive/IndustryGPT`.
2. Open `notebooks/IndustryGPT_AgriGPT.ipynb` in Colab → Runtime → **T4 GPU** → Run all (≈ 1.5 h including evaluation).
3. The LoRA adapter is saved to `models/agrigpt-qwen2.5-1.5b-lora` on Drive. Later sessions skip training automatically and go straight to the demo (Section 8, `share=True` link).

Locally (after copying the adapter folder from Drive):
```bash
pip install -r requirements.txt
ADAPTER=models/agrigpt-qwen2.5-1.5b-lora python app.py
```

## Key design decisions
| Decision | Why |
|---|---|
| Qwen2.5-1.5B-Instruct | Best ungated quality-per-parameter that trains on a free T4. Multilingual base for a future Hindi version |
| QLoRA (4-bit NF4, r=16, all linear layers) | Trains ~1% of weights, fits in T4 memory, 70 MB adapter, avoids catastrophic forgetting |
| 3 epochs + early stopping (cap 25) | Validation loss flattens after 2-3 epochs. More epochs would memorise |
| Loss on answer tokens only | Model learns to answer, not to reproduce prompts |
| RAFT-style training notes | Model learns to use relevant retrieved notes and ignore distractors |
| Domain guard (embedding similarity) | Refuses off-topic questions before calling the LLM |
| Leakage guard on test split | Paraphrased test questions moved to train, so scores are honest |

## Evaluation
Held-out test set, 4 configurations (Base, Base+RAG, Fine-tuned, Fine-tuned+RAG) × ROUGE-L, semantic similarity and key-term recall, a Wilcoxon signed-rank significance test, and a 40-question guardrail test (off-topic refusal and farming false-refusal). See notebook Section 7.
