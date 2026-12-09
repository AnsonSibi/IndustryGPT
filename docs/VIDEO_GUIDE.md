# Explanation video: talking points (aim for 16-18 min; must be 15-25)

These are bullet cues, not a script: say them in your own words and fill in the 📝 numbers from your Colab run. **The bot must be demonstrated live.** Chat with the Gradio app while recording; a pre-recorded clip of the bot is not enough.

**Before recording:** open the notebook in Colab on a T4. If you already trained, run sections 1 and 5, the "load the saved adapter" cell, the section 6 `ask` cell, and the Gradio cell. Otherwise run all.

---

## 1. Introduction (1.5 min): *notebook header*
- Built **AgriGPT**, a chatbot for **Agriculture & Food Production** that answers farmers' questions.
- Goal: industry-specific conversational AI that gives practical, India-relevant farming advice.
- Stack: pre-trained **Qwen2.5-1.5B-Instruct** from **Hugging Face**, fine-tuned with **QLoRA** on **Google Colab (T4 GPU)** using a **domain-specific dataset** (Kisan Call Centre + agriculture Q&A), served with **Gradio**.

## 2. Problem understanding (2 min): *Problem Statement*
- A generic chatbot gives vague advice. It doesn't know Indian seasons (Kharif/Rabi), local pesticide names and doses per acre, or schemes like PM-KISAN.
- Experts (KCC, KVKs) are limited by staff and hours, and they answer the same questions every season.
- Queries the bot handles: pest and disease control, fertiliser doses, sowing, varieties, livestock basics, government schemes.
- Value: instant 24x7 answers for common questions, so experts can focus on hard cases.

## 3. Industry selection & data collection (2 min): *sections 2-4, Charts 1-3*
- Why agriculture: huge workforce, real advice gap, open government data (KCC).
- Sources: KCC call logs (real farmer conversations), two Hugging Face Q&A datasets, my own 71 examples.
- Data quality problems found: duplicates (~90% in one dataset), 37% weather calls, Hindi/Hinglish/Luganda text, ALL-CAPS answers, phone numbers.
- Cleaning: ~138,000 → 7,187 pairs (show the cleaning chart). Fair test set: reworded test questions moved to training.
- Why it matters: messy or duplicated data → the bot repeats itself or answers in the wrong language.

## 4. Model selection & fine-tuning (2.5 min): *sections 5, 7-10*
- Why Qwen2.5-1.5B-Instruct: already a chat model, small enough for a free T4, open licence.
- How it was adapted (don't just say "it works"):
  - Each pair formatted as a chat (system prompt → question → answer).
  - Trained only on answer tokens (labels = -100 for the question part).
  - 4-bit quantization + LoRA adapters on attention and feed-forward layers, ~1% of parameters trained.
- Setup: T4, fp16, batch 8 × 2, learning rate 2e-4, **2 epochs (limit 25)**. 📝 training time ___ min.
- Show the loss chart. 📝 validation loss ___ → ___.

## 5. Bot design & query handling (2 min): *sections 6, 12, 13*
- Flow: user question → chat template with system prompt → fine-tuned model → answer in Gradio.
- System prompt: AgriGPT identity, practical doses, follow label instructions, contact the KVK.
- Greedy decoding + repetition penalty for consistent answers. Refusal examples teach it to decline off-topic questions.

## 6. Evaluation, demo & practical relevance (2 min + 3-4 min live demo): *section 11, then Gradio*
- Show the before vs after table on the 3 demo questions.
- ROUGE-L on 40 unseen test questions: 📝 base ___ vs AgriGPT ___.
- **LIVE DEMO** (type the questions yourself):
  1. "How do I control stem borer in paddy?"
  2. "My tomato leaves are curling upward. What should I do?"
  3. "How can I get Rs 6000 under PM-KISAN?"
  4. "How do I make vermicompost?"
  5. "Who won the cricket World Cup?" → polite refusal.
- Use cases: KCC/KVK first-line assistant, agri-input company support, a WhatsApp bot for farmers.

## 7. Challenges, limitations & improvements (1.5 min): *section 14*
- Challenges: messy multilingual data, hallucination risk (wrong dose), limited free GPU.
- Limitations: English only, no live weather/prices, some old advice.
- Improvements: Hindi + voice, weather/price APIs, retrieval (RAG) from verified documents, expert evaluation.

## 8. Learnings & future extension (1.5 min): *Conclusion*
- Data quality mattered more than anything else.
- A small fine-tuned model beats a generic one on domain questions (show before/after again).
- The Industry Immersion research paper will build on this (write it yourself: it must be original and human-written).

---

## Follow-up interview questions: points to cover

**Why this industry?** Big real-world need, repetitive well-defined questions, open government data with real farmer conversations, and allowed under the Industry Immersion rules.

**How did you collect and validate the data?** Public Hugging Face datasets + the KCC open-data sample + my own examples. Validated by checking duplicates, languages and categories, cleaning step by step with spot checks, and keeping the test set free of reworded training questions.

**How does fine-tuning improve domain performance?** It teaches the model the vocabulary (product names, doses, units), answer style and priorities of farming advice. LoRA does this cheaply without the model forgetting general language. Evidence: the before/after answers and the higher ROUGE-L.

**How would you reduce hallucinations?** Already: greedy decoding, repetition penalty, system prompt with safety rules, refusal training. Next: retrieval from verified documents (RAG), an approved-pesticide list, and "consult your KVK" when unsure.

**How would you check the bot is useful?** Expert ratings of correctness and safety, user thumbs up/down, how many helpline calls it handles, and comparing it against the current helpline.
