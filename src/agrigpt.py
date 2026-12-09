"""
AgriGPT - bot core shared by the Colab notebook and app.py.

Pipeline for one user turn:
  1. Domain guard  : embed the question, compare with the knowledge base (KB). Very low similarity
                     -> polite refusal without calling the LLM (saves GPU time, blocks off-topic use).
  2. Retrieval     : top-k most similar verified Q&A pairs from the KB (sentence-transformers).
  3. Prompt        : system prompt + (optional) retrieved notes + recent chat history + question.
  4. Generation    : fine-tuned Qwen2.5 + LoRA adapter.
"""
from __future__ import annotations

import inspect
import random
import re
from dataclasses import dataclass, field

import numpy as np

SYSTEM_PROMPT = (
    "You are AgriGPT, an expert agricultural advisor for Indian farmers and food producers. "
    "Give clear, practical, step-by-step answers. Mention doses per acre or per litre of water when relevant, "
    "prefer integrated pest management, remind farmers to follow pesticide label instructions, and suggest "
    "contacting the local Krishi Vigyan Kendra (KVK) or agriculture officer for field-specific diagnosis. "
    "If reference notes are given, use them only when they are relevant. "
    "If a question is not about agriculture, livestock or food production, politely decline."
)
REFUSAL = (
    "I'm AgriGPT, an assistant for agriculture and food production, so I can't help with that. "
    "Ask me about crops, soil, fertilisers, pests and diseases, irrigation, livestock, farm schemes or food processing."
)
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Calibrated on held-out data (see notebook, section 7): off-topic questions score <= ~0.53,
# real farming questions >= ~0.6. Below HARD_REFUSE we refuse outright; between the two
# thresholds the fine-tuned model (trained on refusal examples) decides.
HARD_REFUSE = 0.35
USE_CONTEXT = 0.50


# --------------------------------------------------------------------------- retrieval
@dataclass
class KnowledgeBase:
    questions: list[str]
    answers: list[str]
    sources: list[str]
    embedder: object = None
    emb: np.ndarray = field(default=None, repr=False)

    @classmethod
    def build(cls, df, embedder=None):
        """df needs columns question/answer/source. Guardrail rows are excluded from retrieval."""
        from sentence_transformers import SentenceTransformer
        df = df[~df["category"].astype(str).str.startswith("Guardrail")] if "category" in df else df
        kb = cls(df["question"].tolist(), df["answer"].tolist(), df["source"].tolist())
        kb.embedder = embedder or SentenceTransformer(EMBED_MODEL)
        kb.emb = kb.embedder.encode(kb.questions, batch_size=128, normalize_embeddings=True,
                                    show_progress_bar=False)
        return kb

    def search(self, query: str, k: int = 3, exclude: str | None = None):
        q = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = self.emb @ q
        order = np.argsort(-sims)
        hits = []
        for i in order:
            if exclude is not None and self.questions[i] == exclude:
                continue
            hits.append({"question": self.questions[i], "answer": self.answers[i],
                         "source": self.sources[i], "score": float(sims[i])})
            if len(hits) == k:
                break
        return hits


def format_context(hits) -> str:
    return "\n".join(f"- Q: {h['question']}\n  A: {h['answer']}" for h in hits)


def build_user_message(question: str, hits=None) -> str:
    if not hits:
        return question
    return ("Reference notes from verified agricultural Q&A (may or may not be relevant):\n"
            f"{format_context(hits)}\n\nFarmer's question: {question}")


def build_messages(question: str, hits=None, history=None):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-4:]:                    # last 2 exchanges for conversational context
        msgs.append({"role": turn["role"], "content": turn["content"]})
    msgs.append({"role": "user", "content": build_user_message(question, hits)})
    return msgs


# --------------------------------------------------------------------------- training examples
def raft_context(kb: KnowledgeBase, question: str, answer: str, k: int = 3, p_gold: float = 0.5,
                 rng: random.Random | None = None):
    """Retrieval-augmented fine-tuning (RAFT-style) context for one training example.

    With probability p_gold the gold Q&A is among the notes (model learns to use good context);
    otherwise only neighbours/distractors are shown (model learns not to blindly copy context).
    """
    rng = rng or random
    hits = kb.search(question, k=k + 1, exclude=question)[:k]
    if rng.random() < p_gold:
        hits = hits[:k - 1] + [{"question": question, "answer": answer, "source": "gold", "score": 1.0}]
        rng.shuffle(hits)
    return hits


def tokenize_example(tokenizer, messages, answer: str, max_len: int = 512):
    """Chat-template the prompt, append the answer, mask the prompt tokens out of the loss."""
    # render to text first: works the same on transformers 4.x and 5.x
    prompt_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    max_prompt = max_len - min(len(answer_ids), max_len // 2)
    if len(prompt_ids) > max_prompt:                       # trim the (long) reference notes, keep the end
        prompt_ids = prompt_ids[:8] + prompt_ids[-(max_prompt - 8):]
    input_ids = (prompt_ids + answer_ids)[:max_len]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_len]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


# --------------------------------------------------------------------------- generation
def generate(model, tokenizer, messages_batch, max_new_tokens: int = 256, temperature: float = 0.3,
             top_p: float = 0.9, repetition_penalty: float = 1.1):
    """Batched generation. messages_batch: list of chat message lists."""
    import torch
    tokenizer.padding_side = "left"
    texts = [tokenizer.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_batch]
    enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
              pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else:
        kw.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    gen = out[:, enc["input_ids"].shape[1]:]
    return [tokenizer.decode(g, skip_special_tokens=True).strip() for g in gen]


class AgriBot:
    def __init__(self, model, tokenizer, kb: KnowledgeBase, use_rag: bool = True, k: int = 3):
        self.model, self.tokenizer, self.kb, self.use_rag, self.k = model, tokenizer, kb, use_rag, k

    def answer(self, question: str, history=None, use_rag: bool | None = None, temperature: float = 0.3,
               max_new_tokens: int = 320):
        use_rag = self.use_rag if use_rag is None else use_rag
        hits = self.kb.search(question, k=self.k)
        top = hits[0]["score"] if hits else 0.0
        if top < HARD_REFUSE:
            return REFUSAL, [], top
        ctx = [h for h in hits if h["score"] >= USE_CONTEXT] if use_rag else []
        msgs = build_messages(question, ctx, history)
        reply = generate(self.model, self.tokenizer, [msgs], max_new_tokens=max_new_tokens,
                         temperature=temperature)[0]
        return reply, ctx, top


# --------------------------------------------------------------------------- Gradio UI
def _text(content) -> str:
    """Gradio 4/5 store message content as str; Gradio 6 may use a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content)


EXAMPLES = [
    "How do I control stem borer in paddy?",
    "My tomato leaves are curling upward and plants are stunted. What should I do?",
    "What is the right fertiliser dose for wheat per acre?",
    "How can I get Rs 6000 under PM-KISAN?",
    "How do I identify fall armyworm in maize?",
    "What is the difference between Kharif and Rabi crops?",
    "How do I make vermicompost?",
    "Who won the cricket World Cup?",
]


def build_ui(bot: AgriBot):
    import gradio as gr

    chat_kwargs = {"height": 480, "label": "AgriGPT"}
    if "type" in inspect.signature(gr.Chatbot.__init__).parameters:
        chat_kwargs["type"] = "messages"

    def respond(message, history, use_rag, temperature):
        history = history or []
        clean_hist = [{"role": h["role"], "content": _text(h["content"])} for h in history
                      if isinstance(h, dict) and h.get("role") in ("user", "assistant")]
        reply, ctx, top = bot.answer(message, clean_hist, use_rag=use_rag, temperature=temperature)
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": reply}]
        if ctx:
            src = "\n\n".join(f"**{i+1}. [{h['source']} | sim {h['score']:.2f}]** {h['question']}\n> {h['answer']}"
                              for i, h in enumerate(ctx))
        else:
            src = f"_No knowledge-base notes used (top similarity {top:.2f})._"
        return "", history, src

    with gr.Blocks(title="AgriGPT") as demo:
        gr.Markdown("# 🌾 AgriGPT — Agriculture & Food Production Assistant\n"
                    "Fine-tuned **Qwen2.5-1.5B-Instruct** (QLoRA) on Kisan Call Centre logs + agricultural Q&A, "
                    "with retrieval from a verified knowledge base. *Always confirm pesticide doses with the product "
                    "label and your local KVK.*")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(**chat_kwargs)
                msg = gr.Textbox(placeholder="Ask a farming question, e.g. 'How do I control aphids in mustard?'",
                                 label="Your question")
                with gr.Row():
                    send = gr.Button("Ask", variant="primary")
                    clear = gr.Button("Clear")
            with gr.Column(scale=2):
                use_rag = gr.Checkbox(value=True, label="Use knowledge-base retrieval (RAG)")
                temperature = gr.Slider(0.0, 1.0, value=0.3, step=0.1, label="Temperature")
                gr.Markdown("### Retrieved knowledge-base notes")
                sources = gr.Markdown()
        gr.Examples(EXAMPLES, inputs=msg)
        send.click(respond, [msg, chatbot, use_rag, temperature], [msg, chatbot, sources])
        msg.submit(respond, [msg, chatbot, use_rag, temperature], [msg, chatbot, sources])
        clear.click(lambda: ([], "", ""), None, [chatbot, msg, sources])
    return demo


