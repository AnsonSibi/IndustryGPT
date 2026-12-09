# Explanation video: talking points (target 18-20 min, must be 15-25)

These are bullet cues, not a script. Say them in your own words and fill in the 📝 numbers from your own Colab run. **The bot must be demonstrated live.** Run the Gradio app in Colab while recording; a pre-recorded clip is not enough.

**Before recording:** open the notebook in Colab with the T4 runtime. Because the adapter is already on Drive, `SKIP_TRAINING` is `True`. Run all cells up to Section 8 so the Gradio link is ready (the evaluation cells already show their outputs). Keep the notebook, the Gradio tab and the HF dataset pages open in tabs.

---

## 1. Introduction (1.5 min): *show the notebook header*
- What I built: **AgriGPT**, an industry-specific conversational AI (NLP / generative AI) for **Agriculture & Food Production**.
- Goal: answer farmers' practical questions (pests, fertiliser doses, varieties, sowing, schemes) accurately and in context, and decline anything off-topic.
- Stack: pre-trained **Qwen2.5-1.5B-Instruct** from **Hugging Face**, fine-tuned with **QLoRA** on **Google Colab T4**, a **domain-specific dataset** built from Kisan Call Centre logs + agri Q&A, sentence-transformer retrieval, and a **Gradio** UI.

## 2. Problem understanding (2 min): *Problem Statement cell*
- Why a generic chatbot isn't enough: generic, often foreign-context advice. It doesn't know Kharif/Rabi timing, Indian product formulations, per-acre doses, PM-KISAN/PMFBY, or how farmers phrase things ("paddy stem borer", "jhulsa in potato").
- Why industry context matters: in farming, a vague or wrong answer costs a crop or causes pesticide misuse.
- Queries the bot handles: plant protection, nutrient/fertiliser management, varieties & seeds, cultural practices, weeds, livestock basics, schemes, food-business compliance (FSSAI).
- Real problem solved: KCC agronomists answer the same questions every season (Chart 2/3). A bot can deflect the repetitive ones 24x7 so humans handle complex cases.

## 3. Industry selection & data collection (2 min): *Sections 1-3, Charts 1, 3, 6*
- Why agriculture: it employs close to half of India's workforce, has a real advisory gap, and has open government data (KCC). Healthcare/finance are paused for Industry Immersion.
- Sources: KCC call logs (109.5k real calls, i.e. customer interaction logs), two public HF Q&A datasets, and my curated India-specific + guardrail examples.
- Data quality findings (your strongest slide): ~90% duplicates in KisanVaani, 37.5% weather calls, only 56% English KCC answers, Luganda answers hidden in an "English" dataset, phone numbers in answers.
- Preprocessing: walk through the funnel. 138k → 7,187. Mention the leakage guard (honest test set).
- How data quality affects the bot: garbage or duplicated data → memorised, repetitive or wrong-language answers.

## 4. Model selection & fine-tuning (2.5 min): *Section 6 + 7.1-7.3, Chart 10 & 14*
- Why Qwen2.5-1.5B-Instruct: ungated, Apache-2.0, strong for its size, fits a free T4. Show the comparison table.
- **How it was adapted** (avoid saying "it just works"):
  - Chat-format each pair with a system prompt (persona + safety rules).
  - **Loss masking**: train only on answer tokens (show the decoded example cell).
  - **RAFT**: 60% of examples carry retrieved notes; half contain the gold answer, half only distractors.
  - **QLoRA**: 4-bit NF4 base, LoRA r=16 on all attention + MLP layers, ~1% params trainable.
- Training setup: T4, fp16 (no bf16 on T4), batch 8 × accumulation 2, lr 2e-4 cosine, 512 tokens, **3 epochs (cap 25)** with early stopping. 📝 training time ___ min, best val loss ___ at step ___.
- Key considerations: memory (4-bit + gradient checkpointing + paged 8-bit AdamW), over-fitting (val loss + early stopping), sequence length (Chart 10).

## 5. Bot design & query handling (2 min): *Section 7.4, architecture diagram in README*
- Flow: question → embed → **domain guard** (similarity < 0.35 → refuse without calling the LLM) → top-3 KB retrieval (used if similarity ≥ 0.5) → prompt with notes + last 2 turns → fine-tuned model → answer + sources shown in the UI.
- How contextual accuracy was improved: fine-tuning (vocabulary, doses, style) + retrieval (grounding) + RAFT (uses notes properly) + multi-turn history.

## 6. Evaluation, demo & practical relevance (2 min + live demo 3-4 min): *Section 7.5-7.8, then Gradio*
- Testing: 4 configs on a held-out test set; ROUGE-L, semantic similarity, key-term recall; Wilcoxon test; 40-question guardrail test. 📝 quote the main numbers from Chart 15 and the p-values.
- Show 1-2 rows of the qualitative table (base vs AgriGPT).
- **LIVE DEMO** (type the questions yourself):
  1. "How do I control stem borer in paddy?" → point at the retrieved notes panel.
  2. Follow-up: "Is there an organic option?" → multi-turn context.
  3. "How can I get Rs 6000 under PM-KISAN?" → scheme knowledge.
  4. Informal: "my tomato leaves are curling upward" → understands farmer phrasing.
  5. Turn **RAG off**, ask #1 again → compare.
  6. "Who won the cricket World Cup?" → polite refusal.
- Use cases: KCC/KVK first-line assistant, agri-input company support, FPO advisory, a WhatsApp bot for farmers.

## 7. Challenges, limitations & improvements (1.5 min): *Section 9*
- Challenges: noisy multilingual data, hallucination risk, T4 limits, lexical metrics under-rewarding correct paraphrases.
- Limitations: English only, no live weather/prices, some KCC advice is old (banned molecules), weaker livestock/plantation coverage.
- Improvements: Hindi/regional fine-tuning + voice, tool calls for weather/mandi APIs, ICAR package-of-practice document store with re-ranking, banned-pesticide filter, human expert evaluation, image-based pest ID.

## 8. Learnings & future extension (1.5 min): *Conclusion cell*
- Learned: data quality > model size; fine-tuning teaches style/vocabulary while retrieval grounds facts; evaluation must avoid leakage.
- Generic vs industry-tuned: show the base vs AgriGPT answer side by side again.
- Industry Immersion: the research paper will study domain adaptation of LLMs for agricultural extension in India (write it yourself; it must be original and human-written).

---

## Follow-up interview questions: points to cover

**Why did you choose this industry?**
Large real-world need (a huge farming workforce, limited extension staff), repetitive and well-defined queries, and open government data (KCC) with real farmer conversations. It is also allowed under the Industry Immersion restrictions.

**How did you collect and validate the training data?**
Public HF datasets + the KCC open-data sample + curated examples. Validation: profiling (duplicates, languages, query types), rule-based cleaning, manual spot checks of random samples at each step, the cleaning funnel, an embedding relevance check, near-duplicate removal, and a train/test leakage check.

**How does fine-tuning improve domain-specific performance?**
It shifts the model's output distribution toward the domain's vocabulary (product names, formulations, per-acre doses), answer format and priorities. LoRA does this cheaply without forgetting general language skills. The evidence is the base vs fine-tuned scores and the Wilcoxon test.

**How would you reduce hallucinations?**
Already done: retrieval of verified notes shown to the user, RAFT training, low temperature, domain guard, and safety instructions. Next: answer only from retrieved notes for doses, citation checks, a curated up-to-date pesticide list, confidence thresholds that fall back to "consult your KVK", and human review of flagged answers.

**How would you evaluate whether the bot is actually useful?**
Offline: the metrics above plus agronomist ratings (correctness, safety, actionability) on a stratified question set. Online: deflection rate from human helplines, thumbs up/down, repeat usage, escalation rate, and field outcomes (correct product used, cost saved). An A/B test against the existing channel would confirm it.
