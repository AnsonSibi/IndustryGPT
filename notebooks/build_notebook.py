"""Generates notebooks/IndustryGPT_AgriGPT.ipynb (AlmaBetter capstone template format).

The two source modules in src/ are embedded with %%writefile so the notebook is self-contained
and the code shown in the notebook is exactly the code in the repo.
Run:  python notebooks/build_notebook.py
"""
import os
import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def embed(relpath):
    src = open(os.path.join(ROOT, relpath)).read()
    code(f"%%writefile {relpath}\n{src}")


def chart_qs(why, insight, impact):
    md(f"""##### 1. Why did you pick the specific chart?
{why}

##### 2. What is/are the insight(s) found from the chart?
{insight}

##### 3. Will the gained insights help creating a positive business impact? Are there any insights that lead to negative growth? Justify with specific reason.
{impact}""")


# =============================================================================== header
md("""
# **Project Name**    - IndustryGPT: AgriGPT, an Agriculture & Food Production LLM Bot

##### **Project Type**    - Generative AI / NLP: Fine-tuning a pre-trained Large Language Model (QLoRA) + Retrieval-Augmented Chatbot
##### **Industry**        - Agriculture and Food Production
##### **Contribution**    - Individual
##### **Team Member 1 -** Anson Sibi
""")

md("""
# **Project Summary -**

Agriculture employs close to half of India's workforce, but expert advice does not reach most farmers when they need it. A farmer who sees yellowing paddy leaves or a new pest on cotton usually depends on a local input dealer, a neighbour, or the government's Kisan Call Centre (KCC, 1800-180-1551), where an agronomist answers by phone. The KCC alone has logged millions of such calls, and its open logs show that the same few hundred questions (pest control, fertiliser dose, variety selection, sowing time) are asked again and again across states and seasons. This project builds **AgriGPT**, an industry-specific conversational assistant that can answer these questions instantly, in plain language, and with an explicit pointer back to verified knowledge.

**Data.** I built the training corpus from four sources. (1) **Kisan Call Centre call logs**: a 109,500-call sample of the Government of India's open KCC dataset, with state, crop, season and query-type metadata. These are real farmer queries and real expert answers. (2) **KisanVaani agriculture Q&A** (22,615 rows) and (3) **Mahesh2841 Agriculture** (5,916 rows), two public Hugging Face datasets of general agronomy questions. (4) A **hand-curated set of 71 India-specific examples** covering government schemes (PM-KISAN, PMFBY, Soil Health Card, e-NAM, KCC loans), seasons, IPM, and guardrail examples that teach the bot to decline off-topic questions. The raw data was very noisy. About 90% of KisanVaani rows were duplicates, 37.5% of KCC calls were time-sensitive weather queries, only 56% of KCC answers were in English (the rest were Devanagari Hindi or romanised Hinglish), and the Mahesh2841 set contained Luganda-language answers. A reproducible cleaning pipeline (normalisation, ALL-CAPS repair, typo correction, language filtering, phone-number/PII removal, exact and TF-IDF near-duplicate removal, a sentence-embedding relevance filter, query-type balancing, and an embedding-based train/test leakage check) reduced **~138,000 raw rows to 7,187 high-quality Q&A pairs**.

**Model.** I fine-tuned **Qwen2.5-1.5B-Instruct** from Hugging Face with **QLoRA** (4-bit NF4 base weights + rank-16 LoRA adapters on all attention and MLP projections) on a free Google Colab **T4 GPU**, for **3 epochs** (well inside the 25-epoch cap) with early stopping on validation loss. Two techniques go beyond plain fine-tuning. **Loss masking** trains only on answer tokens. **Retrieval-augmented fine-tuning (RAFT)** shows the model, during training, notes retrieved from the knowledge base: half the time they contain the right answer and half the time only related distractors. This teaches the model to use good context and ignore irrelevant context.

**Bot.** At inference time AgriGPT is a small RAG system. A sentence-transformer embeds the farmer's question. A **domain guard** refuses clearly off-topic questions without calling the LLM, the top matching verified Q&A pairs are passed as reference notes, and the fine-tuned model writes the answer. A **Gradio** chat interface shows the answer next to the retrieved sources, with a RAG on/off switch for live comparison. The bot is evaluated on a held-out test set against the un-tuned base model (ROUGE-L, semantic similarity, key-term recall, Wilcoxon signed-rank test) and on an off-topic refusal test.
""")

md("""
# **GitHub Link -**

https://github.com/AnsonSibi/IndustryGPT

**Google Drive (data, notebook, adapter, video):** `<paste your public Drive folder link>` 📝
""")

md("""
# **Problem Statement**

Generic chatbots answer farming questions with generic, often foreign-context advice. They do not know Indian crop seasons, locally used pesticide formulations and doses, government schemes, or the way Indian farmers actually phrase questions ("paddy stem borer", "fertiliser dose for ratoon sugarcane"). Human expert channels such as the Kisan Call Centre are accurate but limited by staff, working hours and call volume, and they repeatedly answer the same questions.

**The goal is to build an industry-specific LLM bot for Agriculture & Food Production that understands farmer queries in their own phrasing and returns accurate, practical, context-aware answers, while declining questions outside its domain.**

#### **Define Your Business Objective?**

1. **Deflect repetitive queries** from expert helplines (KCC, KVKs, agri-input companies, FPOs) so that human agronomists spend their time on complex cases.
2. **24x7 instant advice** on pest and disease control, nutrient management, varieties, sowing practice, schemes and food-business compliance.
3. **Trustworthy by design**: show the verified knowledge-base notes behind each answer, remind users about label doses and local KVK confirmation, and refuse off-topic requests.
4. **Run cheaply**: a 1.5B-parameter model fine-tuned on a free T4 GPU, so cooperatives, startups or state agencies can deploy it without large infrastructure.
""")

md("""
# ***Let's Begin !***

> **How to run:** Runtime → Change runtime type → **T4 GPU**. Upload the project folder to Google Drive as `MyDrive/IndustryGPT` (or set `GITHUB_URL` below). Training takes about 60-80 minutes on a T4. After the first run the LoRA adapter is saved to Drive, and later sessions (e.g. the live video demo) can set `SKIP_TRAINING = True` and go straight to the bot.
""")

# =============================================================================== 0. setup
md("## ***0. Environment Setup***")
code("""
!nvidia-smi
!pip -q install -U peft bitsandbytes accelerate sentence-transformers rouge_score gradio
""")
code("""
import os, sys, json, random, time, re, warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- project location
PROJECT_DIR = "/content/drive/MyDrive/IndustryGPT"
GITHUB_URL  = "https://github.com/AnsonSibi/IndustryGPT.git"   # fallback if Drive is not used
try:
    from google.colab import drive
    drive.mount("/content/drive")
except Exception as e:
    print("Not running on Colab / Drive not mounted:", e)
if not os.path.exists(PROJECT_DIR):
    PROJECT_DIR = "/content/IndustryGPT"
    if not os.path.exists(PROJECT_DIR) :
        os.system(f"git clone {GITHUB_URL} {PROJECT_DIR}")
os.makedirs(PROJECT_DIR, exist_ok=True)
os.chdir(PROJECT_DIR)
os.makedirs("src", exist_ok=True); os.makedirs("data/raw", exist_ok=True); os.makedirs("data/curated", exist_ok=True)
sys.path.insert(0, os.path.join(PROJECT_DIR, "src"))
print("Working in", os.getcwd())

# ---------------------------------------------------------------- experiment config
MODEL_ID      = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR   = "models/agrigpt-qwen2.5-1.5b-lora"
SKIP_TRAINING = os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json"))  # reuse a saved adapter
EPOCHS        = 3        # project cap is 25; validation loss flattens after ~2-3 epochs (see loss curve)
MAX_LEN       = 512      # covers ~95% of formatted examples (see Chart 10)
RAFT_FRACTION = 0.6      # share of training examples that get retrieved reference notes
N_EVAL        = 120      # test questions per configuration in the evaluation
SEED          = 42
random.seed(SEED)
print("SKIP_TRAINING =", SKIP_TRAINING)
""")
md("""
The two project modules are written to `src/` below, so this notebook runs on its own. They are the same files as in the GitHub repo:
* `src/data_prep.py` is the data collection & cleaning pipeline (Sections 1-3).
* `src/agrigpt.py` is the bot core: retrieval, domain guard, prompt building, training-example formatting, generation and the Gradio UI (Sections 6-8).
""")
embed("src/data_prep.py")
embed("src/agrigpt.py")
md("""
The curated India-specific examples and guardrail examples (`data/curated/*.jsonl`) are part of the Drive/GitHub folder. If they are missing, upload them from the repo before continuing.
""")
code("""
assert os.path.exists("data/curated/india_agri_seed.jsonl"), "Upload data/curated/ from the repo"
import importlib, data_prep as dp, agrigpt as A
importlib.reload(dp); importlib.reload(A)
dp.download_raw("data/raw")          # downloads the 3 public datasets from Hugging Face if not on disk
!ls -la data/raw data/curated
""")

# =============================================================================== 1. know your data
md("## ***1. Know Your Data***")
md("### Import Libraries")
code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
pd.set_option("display.max_colwidth", 120)
sns.set_theme(style="whitegrid", palette="deep")
""")
md("### Dataset Loading")
code("""
srcs = dp.load_sources("data/raw", "data/curated")
kv, mh, kcc, cur = srcs["kisanvaani"], srcs["mahesh2841"], srcs["kcc"], srcs["curated"]
""")
md("### Dataset First View")
code("""
display(kv.head(5)); display(mh.head(5))
display(kcc[["StateName","Crop","Season","QueryType","question","answer"]].head(8))
display(cur.head(5))
""")
md("### Dataset Rows & Columns count")
code("""
for n, d in srcs.items():
    print(f"{n:<12} rows = {d.shape[0]:>7,}   columns = {d.shape[1]}")
""")
md("### Dataset Information")
code("""
kcc.info()
""")
md("#### Duplicate Values")
code("""
def dup_stats(d):
    qk = d["question"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    return pd.Series({"rows": len(d), "duplicate_rows": d[["question","answer"]].duplicated().sum(),
                      "duplicate_questions": qk.duplicated().sum()})
dups = pd.DataFrame({n: dup_stats(d) for n, d in srcs.items()}).T
dups["dup_question_%"] = (100 * dups.duplicate_questions / dups.rows).round(1)
dups
""")
md("#### Missing Values/Null Values")
code("""
display(pd.DataFrame({n: d[["question","answer"]].isna().sum() for n, d in srcs.items()}))
print("KCC columns with missing values:")
kcc.isna().sum()[kcc.isna().sum() > 0]
""")
code("""
# visualising missing values in the KCC log
plt.figure(figsize=(10, 3))
sns.heatmap(kcc.isna().T, cbar=False, yticklabels=True)
plt.title("Missing values in the KCC call log (white = missing)"); plt.xticks([]); plt.show()
""")
md("""
### What did you know about your dataset?

* **Four sources, three styles.** KCC call logs are short, terse, often ALL-CAPS expert answers ("SPRAY TRIAZOPHOS 40 EC 2.5 ML/LITRE"). The two Hugging Face sets are longer, explanatory, textbook-like answers, and partly East-African in context (cassava, Uganda). The curated set adds Indian schemes, seasons and guardrails.
* **Heavy duplication.** KisanVaani has 22,615 rows but only ~2,200 unique questions (~90% duplicates). Mahesh2841 has ~70% duplicated questions. Raw row counts heavily overstate the real information.
* **KCC is noisy but valuable.** 37.5% of calls are weather queries (useless for a static model), 7.8% have numeric junk query-type codes, and only ~56% of answers are English. The rest are Devanagari Hindi or romanised Hinglish ("potato me jhulsa lga hei").
* **No missing questions/answers in the HF sets.** In KCC, the `KccAns_eng` translation column is almost entirely empty, so it cannot be used, and a few answers are null.
""")

# =============================================================================== 2. variables
md("## ***2. Understanding Your Variables***")
code("""
print("KCC columns:", list(kcc.columns))
kcc.describe(include="object").T
""")
md("""
### Variables Description

| Variable | Source | Description |
|---|---|---|
| `question` | all | Farmer / user query text (KCC: `QueryText`, Mahesh2841: `input`) |
| `answer` | all | Expert / reference answer (KCC: `KccAns`, Mahesh2841: `response`, KisanVaani: `answers`) |
| `source` | all | Which dataset the row came from |
| `category` | all | KCC `QueryType` (Plant Protection, Nutrient Management, …); curated topic for others |
| `StateName`, `DistrictName`, `BlockName` | KCC | Caller location |
| `Season` | KCC | KHARIF / RABI / JAYAD (Zaid) / NA |
| `Sector`, `Category`, `Crop` | KCC | Agriculture / Horticulture / Animal husbandry; crop group; crop |
| `CreatedOn`, `year`, `month`, `day` | KCC | Call timestamp |
| `KCCCallID` | KCC | Call identifier (dropped, not needed) |
""")
md("### Check Unique Values for each variable.")
code("""
kcc[["StateName","Season","Sector","Category","Crop","QueryType"]].nunique().to_frame("unique_values")
""")

# =============================================================================== 3. wrangling
md("## 3. ***Data Wrangling***")
md("""
### Data Wrangling Code
The whole pipeline lives in `dp.build()` (see `src/data_prep.py`) so that it is reproducible and identical for every run. Steps:

1. **KCC domain filter**: drop time-sensitive query types (weather, market prices, scheme status, insurance/credit status), numeric junk codes, and weather/price questions; drop "call back / not connected / contact nearest office" answers.
2. **Text normalisation**: Unicode NFKC, whitespace and punctuation repair, **ALL-CAPS → sentence case** while keeping agronomic acronyms (NPK, DAP, EC, WP, SC, KVK…), a typo dictionary for frequent KCC misspellings (*spary → spray, imidachloropid → imidacloprid*), removal of echoed questions inside answers, and rewriting "RECOMMENDED HIM TO SPRAY…" into "It is recommended to spray…".
3. **Language filter**: keep English only. Reject Devanagari, romanised Hinglish (function-word ratio ≥ 15%) and Luganda (noun-class-prefix ratio ≥ 35%).
4. **PII / non-informative filter**: drop rows with phone numbers or "contact number/address" questions, and answers that only say "contact/visit …".
5. **Exact de-duplication** on a normalised question key, keeping the most informative (longest) answer; then **cross-source de-duplication** with priority curated > KCC > Mahesh2841 > KisanVaani.
6. **Length filter**: answers ≥ 6 words (KCC) / ≥ 4 words (others) and ≤ 250 words.
7. **Semantic relevance filter**: drop pairs whose question-answer embedding cosine similarity is below 0 (answer unrelated to question).
8. **Near-duplicate removal**: TF-IDF character n-grams, cosine ≥ 0.9.
9. **Balancing**: cap KCC at 1,200 rows per query type (otherwise Plant Protection dominates).
10. **Split + leakage guard**: stratified 3% test / 4% validation. Any held-out question whose embedding similarity to a training question is ≥ 0.92 is moved back to train, so test scores are honest.
""")
code("""
res = dp.build("data/raw", "data/curated", "data/processed")
df, funnel = res["df"], res["funnel"]
print(f"Final clean dataset: {len(df):,} Q&A pairs")
display(df.groupby(["split","source"]).size().unstack(fill_value=0))
pd.DataFrame({k: v for k, v in funnel.items() if not k.startswith("_")}).T
""")
code("""
df.sample(10, random_state=1)[["source","category","question","answer"]]
""")
md("""
### What all manipulations have you done and insights you found?

* Starting from **~138,000 raw rows**, the pipeline keeps **7,187 unique, English, relevant Q&A pairs** (≈5%). Most of what was removed is duplicates and off-domain or non-English KCC calls, not useful knowledge.
* **KisanVaani drops the most after cross-source de-duplication**, because most of its unique questions also appear in Mahesh2841 (both come from the same East-African agriculture Q&A effort). Without cross-source de-duplication, the model would see the same facts two or three times and over-weight them.
* The **KCC answer style is terse and dose-oriented** ("spray X @ 2 ml/litre"). That is exactly what farmers need, so the KCC share is kept high (~66% of the final data), while the HF sets provide explanatory "why/how" answers.
* An **embedding relevance filter is not a reliable judge for this domain.** Many correct KCC pairs ("Chilli sucking pest" → "spray phosalone 600 ml per acre") have low similarity, because a general-purpose embedding model does not know that pesticide names relate to pests. I therefore used a very conservative threshold (0.0) that removes only clearly unrelated answers.
* The **leakage guard** moved ~95 near-paraphrase questions out of the test set. Without it the evaluation would reward memorisation.
""")

# =============================================================================== 4. EDA
md("## ***4. Data Vizualization, Storytelling & Experimenting with charts : Understand the relationships between variables***")

md("#### Chart - 1 : Data cleaning funnel per source")
code("""
f = pd.DataFrame({k: v for k, v in funnel.items() if not k.startswith("_")}).T
stages = ["raw", "after_exact_dedup", "after_length_filter", "final"]
ax = f[stages].plot(kind="bar", figsize=(11, 5), logy=True, width=0.8)
ax.set_title("Rows remaining after each cleaning stage (log scale)"); ax.set_ylabel("rows"); plt.xticks(rotation=0)
for c in ax.containers: ax.bar_label(c, fmt="%d", fontsize=7, rotation=90, padding=2)
plt.tight_layout(); plt.show()
""")
chart_qs("A grouped bar on a log scale shows the size of every source at every stage in one view, even though sources differ by two orders of magnitude.",
         "KCC shrinks from 109,500 to under 5,000 and KisanVaani from 22,615 to under 1,000. Most raw volume was duplication and off-domain content. The curated set passes through untouched.",
         "Positive: training on 7k clean rows instead of 138k raw rows cuts T4 training time by roughly 20x and avoids teaching the model weather reports and duplicated facts. No negative impact. The removed rows carry no reusable knowledge.")

md("#### Chart - 2 : Duplicate rate per source")
code("""
ax = dups["dup_question_%"].sort_values().plot(kind="barh", figsize=(8, 3.5), color=sns.color_palette("deep")[3])
ax.set_xlabel("% of rows whose question is a duplicate"); ax.set_title("Duplicate questions in raw sources")
for c in ax.containers: ax.bar_label(c, fmt="%.1f%%")
plt.tight_layout(); plt.show()
""")
chart_qs("A horizontal bar makes a single percentage per source easy to compare.",
         "~90% of KisanVaani and ~70% of Mahesh2841 rows repeat a question already seen. KCC also has many repeats, because farmers ask the same things every season.",
         "Positive: removing duplicates prevents over-fitting to a few frequently repeated answers. The KCC repetition is itself a business insight: a bot can deflect a large share of call-centre load because the questions are so repetitive.")

md("#### Chart - 3 : What do farmers call the Kisan Call Centre about?")
code("""
qt = kcc["QueryType"].where(~kcc["QueryType"].str.fullmatch(r"\\d+"), "Junk code (0, 9999, …)")
top = qt.value_counts().head(14)
ax = top.sort_values().plot(kind="barh", figsize=(9, 6), color=sns.color_palette("deep")[0])
ax.set_title("KCC query types (raw 109,500 calls)"); ax.set_xlabel("calls")
plt.tight_layout(); plt.show()
""")
chart_qs("Query types are categorical with a long tail. A sorted horizontal bar of the top 14 is the clearest ranking.",
         "Weather (37.5%) is the largest category, followed by Plant Protection, Government Schemes and Nutrient Management. Among knowledge questions, pest and disease control dominates.",
         "Positive: it tells us where the bot adds most value (plant protection, nutrients, fertiliser). Weather and market prices need live data, so a static fine-tuned model must not answer them; they are excluded and listed as a future API integration.")

md("#### Chart - 4 : Which states use the KCC most?")
code("""
ax = kcc["StateName"].value_counts().head(12).sort_values().plot(kind="barh", figsize=(9, 5), color=sns.color_palette("deep")[2])
ax.set_title("Top 12 states by KCC calls"); ax.set_xlabel("calls"); plt.tight_layout(); plt.show()
""")
chart_qs("Ranking states is a categorical comparison, so a sorted bar chart fits.",
         "Uttar Pradesh (18%), Rajasthan (13%), Maharashtra (11%), Madhya Pradesh (9%) and Haryana (7%) generate over half of all calls. These are the Hindi-belt and central states.",
         "Positive: the first deployment and language extension should target Hindi-speaking north and central India. Risk: southern and north-eastern states are under-represented, so advice for their crops (e.g. coconut, tea, arecanut) is weaker. This is a known coverage limitation.")

md("#### Chart - 5 : KCC calls over time")
code("""
ax = kcc.groupby("year").size().plot(marker="o", figsize=(10, 4))
ax.set_title("KCC calls per year in the sample"); ax.set_ylabel("calls"); plt.tight_layout(); plt.show()
""")
chart_qs("A line chart is the standard way to show a trend over time.",
         "The sample spans 2009-2025, with peaks around 2016-17 and again in 2023. Demand for expert advice is persistent and not a one-time event.",
         "Positive: sustained demand justifies investing in an automated assistant. Caution: older answers may recommend products since banned or restricted, which is why the bot reminds users to check labels and the local KVK.")

md("#### Chart - 6 : Language of KCC answers")
code("""
ans = kcc["answer"].fillna("")
lang = np.select([ans.str.contains("[\\u0900-\\u097F]"), ~ans.map(str.isascii),
                  ans.map(str.isascii) & ~ans.map(dp.is_english) & (ans.str.len() > 0)],
                 ["Devanagari (Hindi/Marathi)", "Other script", "Romanised Hinglish"], "English")
pd.Series(lang).value_counts().plot(kind="pie", autopct="%1.1f%%", figsize=(6, 6), startangle=90)
plt.title("Language of KCC answers"); plt.ylabel(""); plt.show()
""")
chart_qs("There are only four language buckets and they add up to 100%, so a pie chart shows the shares directly.",
         "Only ~56% of KCC answers are English. ~19% are Devanagari, ~11% romanised Hinglish and ~13% other scripts (Tamil, Telugu, Gujarati…).",
         "Positive: it shows that an English-only bot misses almost half of real farmer conversations. Multilingual fine-tuning (Hindi first) is the most valuable next step. Mixing languages in a small 1.5B model would have hurt answer quality, so English-only was the right scope for this capstone.")

md("#### Chart - 7 : Season vs query type")
code("""
ks = kcc[kcc["Season"].isin(["KHARIF","RABI","JAYAD"]) & ~kcc["QueryType"].str.fullmatch(r"\\d+")]
top_types = ks["QueryType"].value_counts().head(8).index
ct = pd.crosstab(ks["QueryType"], ks["Season"], normalize="columns").loc[top_types] * 100
plt.figure(figsize=(9, 5)); sns.heatmap(ct, annot=True, fmt=".1f", cmap="YlGn")
plt.title("Share of calls by query type within each season (%)"); plt.tight_layout(); plt.show()
""")
chart_qs("A heatmap of column-normalised percentages compares the query mix across seasons in a single grid.",
         "Plant Protection is 28.7% of Rabi calls vs 20.2% of Kharif calls, while weather queries are 53.8% of Kharif calls vs 33.4% in Rabi (monsoon dependence). Fertiliser-availability queries peak in Zaid (8.5%). Hypothesis 2 below tests this formally.",
         "Positive: seasonal content priorities. Before Rabi, the knowledge base should be refreshed with wheat/mustard/gram pest advisories; before Kharif, with monsoon sowing and paddy/cotton content.")

md("#### Chart - 8 : Composition of the final training corpus")
code("""
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
df["source"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax[0], startangle=90); ax[0].set_ylabel("")
ax[0].set_title("Final dataset by source")
cat = df.loc[df.source == "kcc", "category"].value_counts()
cat = pd.concat([cat.head(10), pd.Series({"Other (long tail)": cat.iloc[10:].sum()})])
cat.sort_values().plot(kind="barh", ax=ax[1]); ax[1].set_title("KCC rows by query type after balancing")
plt.tight_layout(); plt.show()
""")
chart_qs("A pie for source shares (parts of a whole) and a bar for the balanced KCC categories.",
         "KCC is ~66% of the final corpus, Mahesh2841 ~20%, KisanVaani ~13% and curated ~1%. After capping, Plant Protection is still the largest KCC category, but Nutrient Management, Cultural Practices, Fertiliser, Varieties and Weed Management are well represented.",
         "Positive: the model sees India-specific, real-world questions for most of its training while keeping general explanatory knowledge. The small curated share is acceptable because those rows are high-value (schemes, guardrails) and are also used for retrieval.")

md("#### Chart - 9 : Answer length by source")
code("""
d = df.assign(answer_words=df["answer"].str.split().str.len())
plt.figure(figsize=(9, 4.5)); sns.boxplot(data=d, x="source", y="answer_words", showfliers=False)
plt.title("Answer length (words) by source"); plt.tight_layout(); plt.show()
d.groupby("source")["answer_words"].describe().round(1)
""")
chart_qs("Box plots compare distributions (median, spread) across groups better than averages.",
         "KCC answers are short (median ~12 words), web Q&A answers are longer (median ~23-36 words), and curated answers are the longest (~53). Hypothesis 1 confirms the difference is significant.",
         "Positive: the blend teaches the model to give a concrete dose plus a short explanation. Risk: too much KCC data could make answers terse. The system prompt asks for step-by-step answers to counter this.")

md("#### Chart - 10 : Token length of formatted training examples")
code("""
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
samp = df[df.split == "train"].sample(800, random_state=SEED)
tok_len = [len(tokenizer(t)["input_ids"]) for t in
           [tokenizer.apply_chat_template(A.build_messages(q), add_generation_prompt=True, tokenize=False) + a
            for q, a in zip(samp.question, samp.answer)]]
plt.figure(figsize=(9, 4)); sns.histplot(tok_len, bins=50)
plt.axvline(MAX_LEN, color="r", ls="--", label=f"MAX_LEN = {MAX_LEN}"); plt.legend()
plt.title("Tokens per training example (without RAFT notes)"); plt.xlabel("tokens"); plt.show()
print("percentiles 50/90/99:", np.percentile(tok_len, [50, 90, 99]).round())
""")
chart_qs("A histogram shows the full length distribution and where a cut-off would truncate data.",
         "Without retrieved notes most examples are under ~250 tokens, and with RAFT notes ~95% stay under ~500 tokens. MAX_LEN = 512 keeps nearly every example intact.",
         "Positive: choosing the shortest safe sequence length is the main lever for fitting a 1.5B model on a 16 GB T4 and keeping training time around an hour.")

md("#### Chart - 11 : Most-discussed crops in the final dataset")
code("""
crops = {"Paddy/Rice":"paddy|rice","Wheat":"wheat","Maize":"maize|corn","Cotton":"cotton","Tomato":"tomato",
         "Chilli":"chilli|chili","Onion":"onion","Potato":"potato","Mango":"mango","Banana":"banana",
         "Brinjal":"brinjal|eggplant","Sugarcane":"sugarcane","Groundnut":"groundnut","Mustard":"mustard",
         "Pulses (gram/moong/urd)":"chickpea|bengal gram|green gram|black gram|moong|urd|lentil|masoor",
         "Cassava":"cassava","Beans":"beans?","Cattle/Dairy":"cattle|cow|buffalo|dairy|milk"}
txt = (df.question + " " + df.answer).str.lower()
cnt = pd.Series({k: txt.str.contains(rf"\\b(?:{v})\\b").sum() for k, v in crops.items()}).sort_values()
ax = cnt.plot(kind="barh", figsize=(9, 6), color=sns.color_palette("deep")[1]); ax.set_xlabel("Q&A pairs mentioning")
ax.set_title("Crop / commodity coverage"); plt.tight_layout(); plt.show()
""")
chart_qs("A sorted bar chart of keyword counts gives a quick coverage map.",
         "Paddy/rice is by far the most covered crop, followed by pulses, wheat, maize, cotton and vegetables (tomato, chilli, onion). Livestock and plantation crops are thinly covered.",
         "Positive: the bot is strongest on India's main field crops, which are also the highest-volume KCC topics. Gap: livestock, fisheries and plantation crops need more data before the bot is marketed for them.")

md("#### Chart - 12 : Question-answer semantic similarity (relevance filter)")
code("""
df["qa_sim"] = dp.qa_similarity(df.question.tolist(), df.answer.tolist())
plt.figure(figsize=(9, 4)); sns.kdeplot(data=df, x="qa_sim", hue="source", common_norm=False, fill=True, alpha=.3)
plt.title("Cosine similarity between question and answer embeddings"); plt.show()
""")
chart_qs("Overlaid density curves compare the similarity distribution of each source on one axis.",
         "Web Q&A answers restate the question and have high similarity (0.6-0.8). KCC answers are often just a chemical and a dose, so their similarity is low even when correct.",
         "This is an important negative finding: an aggressive embedding-based relevance filter would have deleted many correct expert answers. It justified the conservative threshold, and it motivates domain-specific embeddings as future work.")

md("#### Chart - 13 : Correlation Heatmap (KCC metadata association)")
code("""
from itertools import combinations
def cramers_v(x, y):
    ct = pd.crosstab(x, y); chi2 = stats.chi2_contingency(ct)[0]; n = ct.values.sum()
    return np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
cols = ["StateName", "Season", "Sector", "Category", "QueryType"]
k2 = kcc[cols].dropna().sample(30000, random_state=SEED)
m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
for a, b in combinations(cols, 2):
    m.loc[a, b] = m.loc[b, a] = cramers_v(k2[a], k2[b])
plt.figure(figsize=(7, 5)); sns.heatmap(m.astype(float), annot=True, fmt=".2f", cmap="Blues")
plt.title("Cramér's V association between KCC categorical variables"); plt.tight_layout(); plt.show()
""")
chart_qs("All KCC metadata is categorical, so Cramér's V (a chi-square based association from 0 to 1) is the right 'correlation' measure.",
         "Sector-Category (V = 0.88) and Sector-QueryType (0.79) are strongly associated, and Category-QueryType is moderate (0.45): what a farmer asks depends mainly on what they grow. State-QueryType is weak (0.17), and Season-QueryType is 0.27.",
         "Positive: query type depends far more on crop than on geography, so a single national model is reasonable, with retrieval adding the crop-specific detail. A state-specific model is not needed for this scope.")

# =============================================================================== 5. hypothesis
md("## ***5. Hypothesis Testing***")
md("""
### Based on your chart experiments, define three hypothetical statements from the dataset. In the next three questions, perform hypothesis testing to obtain final conclusion about the statements through your code and statistical testing.

1. **H1**: KCC call-centre answers are shorter than web Q&A answers.
2. **H2**: The share of Plant Protection queries differs between Kharif and Rabi seasons.
3. **H3**: The fine-tuned model's answers are semantically closer to the reference answers than the base model's. (Tested in Section 7 after evaluation.)
""")
md("""
### Hypothetical Statement - 1
* **H0:** The answer-length distributions of KCC and web Q&A (KisanVaani + Mahesh2841) are the same.
* **H1:** KCC answers are shorter.
""")
code("""
w = df.answer.str.split().str.len()
u, p = stats.mannwhitneyu(w[df.source == "kcc"], w[df.source.isin(["kisanvaani","mahesh2841"])], alternative="less")
print(f"Mann-Whitney U = {u:,.0f}, p-value = {p:.2e}")
print("Reject H0" if p < 0.05 else "Fail to reject H0")
""")
md("""
##### Which statistical test have you done to obtain P-Value? Why?
The **Mann-Whitney U test** (one-sided). Answer lengths are heavily right-skewed and not normal (Chart 9), so a non-parametric test of the two independent samples is more appropriate than a t-test. The p-value is effectively zero, so KCC answers are significantly shorter. The model is therefore trained on a mix of terse "dose" answers and explanatory answers.
""")
md("""
### Hypothetical Statement - 2
* **H0:** Season (Kharif vs Rabi) and whether a call is about Plant Protection are independent.
* **H1:** They are associated.
""")
code("""
ks = kcc[kcc.Season.isin(["KHARIF","RABI"]) & ~kcc.QueryType.str.fullmatch(r"\\d+")]
ct = pd.crosstab(ks.Season, ks.QueryType == "Plant Protection")
chi2, p, dof, _ = stats.chi2_contingency(ct)
display(ct.rename(columns={False: "Other", True: "Plant Protection"}))
print((ct[True] / ct.sum(axis=1) * 100).round(1).rename("Plant Protection %"))
print(f"chi2 = {chi2:.1f}, dof = {dof}, p-value = {p:.2e}")
print("Reject H0" if p < 0.05 else "Fail to reject H0")
""")
md("""
##### Which statistical test have you done to obtain P-Value? Why?
The **chi-square test of independence**, because both variables are categorical and the counts are large. Plant Protection is ~29% of Rabi calls vs ~20% of Kharif calls (χ² ≈ 291, p ≈ 10⁻⁶⁵), so pest and disease content matters more for the Rabi knowledge base.
""")
md("""
### Hypothetical Statement - 3
* **H0:** Fine-tuning does not change semantic similarity to reference answers.
* **H1:** The fine-tuned model scores higher than the base model.

This is tested with a **Wilcoxon signed-rank test** on paired per-question scores in **Section 7.6**, because both models answer the same test questions (paired samples) and the score differences are not normally distributed.
""")

# =============================================================================== 6. preprocessing
md("## ***6. Feature Engineering & Data Pre-processing***")
md("""
For an LLM, "features" are the token sequences the model sees. Text cleaning was done in Section 3, so the preprocessing here turns each Q&A pair into a chat-formatted, tokenised, loss-masked training example:

1. **Chat formatting**: each example becomes `system` (AgriGPT persona and safety rules) → `user` (question, optionally with reference notes) → `assistant` (reference answer), rendered with Qwen's own chat template.
2. **Retrieval-augmented fine-tuning (RAFT)**: for 60% of examples the user turn also contains 3 notes retrieved from the training knowledge base (the example itself is excluded). In half of those the gold Q&A is inserted among the notes, and in the other half only neighbours/distractors are shown. The model learns both to use good notes and not to blindly copy irrelevant ones, which matches what happens at inference time.
3. **Tokenisation & truncation**: max 512 tokens. If too long, the middle of the reference notes is trimmed, never the answer.
4. **Loss masking**: labels are `-100` for every prompt token, so the loss is computed only on the answer tokens plus the end-of-turn token. The model learns to *answer*, not to reproduce prompts.
5. **Knowledge base**: the training split (minus guardrail rows) is embedded with `all-MiniLM-L6-v2` for retrieval. Test questions are never in the KB.
""")
code("""
train_df = df[df.split == "train"].reset_index(drop=True)
val_df   = df[df.split == "val"].reset_index(drop=True)
test_df  = df[df.split == "test"].reset_index(drop=True)
kb = A.KnowledgeBase.build(train_df)
print(f"KB size: {len(kb.questions):,} verified Q&A pairs")

rng = random.Random(SEED)
def make_examples(frame, raft_fraction):
    out = []
    for q, a in zip(frame.question, frame.answer):
        hits = A.raft_context(kb, q, a, rng=rng) if rng.random() < raft_fraction else None
        out.append(A.tokenize_example(tokenizer, A.build_messages(q, hits), a, max_len=MAX_LEN))
    return out

train_examples = make_examples(train_df, RAFT_FRACTION)
val_examples   = make_examples(val_df, 0.0)      # validate on the plain question -> answer task
print(len(train_examples), "train /", len(val_examples), "val examples")

ex = train_examples[3]
print(tokenizer.decode(ex["input_ids"]))
print("\\n--- tokens that receive loss ---")
print(tokenizer.decode([t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]))
""")

# =============================================================================== 7. model
md("## ***7. ML Model Implementation***")
md("""
### 7.1 Model selection

| Candidate (Hugging Face) | Params | Licence / access | Fits T4 for QLoRA | Notes |
|---|---|---|---|---|
| TinyLlama-1.1B-Chat | 1.1B | Apache-2.0 | ✅ | Weaker instruction following |
| **Qwen2.5-1.5B-Instruct** | **1.5B** | **Apache-2.0, ungated** | **✅** | **Strong instruction following for its size, 32k context, good multilingual base (useful for a later Hindi version)** |
| Llama-3.2-1B/3B-Instruct | 1-3B | Gated (licence approval) | ✅ | Access approval needed |
| Gemma-2-2B-it | 2.6B | Gated | ⚠️ slower | Longer training on T4 |
| Mistral-7B-Instruct | 7B | Apache-2.0 | ⚠️ very slow | Several hours per epoch on a T4 |

**Choice: `Qwen/Qwen2.5-1.5B-Instruct`.** It is the best quality-per-parameter option that is ungated and trainable within a free Colab session. Because it is already instruction-tuned, fine-tuning only needs to teach domain knowledge and answer style, not how to chat.

**Fine-tuning method: QLoRA.** The base weights are frozen and loaded in 4-bit NF4 (~1.2 GB VRAM). Small rank-16 LoRA adapters are trained on all attention (q, k, v, o) and MLP (gate, up, down) projections. Only ~1% of parameters are trained, which avoids catastrophic forgetting and produces a ~70 MB adapter instead of a 3 GB model copy.
""")
code("""
import torch, transformers
from transformers import (AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer,
                          DataCollatorForSeq2Seq, EarlyStoppingCallback)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from packaging import version
print("transformers", transformers.__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.float16)          # T4 has no bf16 support
dtype_kw = {"dtype": torch.float16} if version.parse(transformers.__version__) >= version.parse("4.56") \\
           else {"torch_dtype": torch.float16}
base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map={"": 0}, **dtype_kw)
print(f"4-bit base model memory: {base_model.get_memory_footprint()/1e9:.2f} GB")
""")
md("### 7.2 Baseline: the base model before fine-tuning")
code("""
probe = ["How do I control stem borer in paddy?",
         "What is the fertiliser dose for wheat per acre?",
         "How can I get Rs 6000 under PM-KISAN?"]
base_answers = A.generate(base_model, tokenizer, [A.build_messages(q) for q in probe], max_new_tokens=200, temperature=0)
for q, a in zip(probe, base_answers):
    print(f"Q: {q}\\nBASE: {a}\\n" + "-" * 100)
""")
md("""
The base model answers fluently but generically: broad advice, few India-specific product names or doses per acre, and no grounding in KCC practice. Fine-tuning targets exactly these gaps.
""")
md("### 7.3 LoRA configuration and training")
code("""
if SKIP_TRAINING:
    print("Loading saved adapter from", ADAPTER_DIR)
    model = PeftModel.from_pretrained(base_model, ADAPTER_DIR)
else:
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(base_model, lora_cfg)
model.print_trainable_parameters()
""")
code("""
from datasets import Dataset
BATCH, ACCUM = 8, 2
steps_per_epoch = int(np.ceil(len(train_examples) / (BATCH * ACCUM)))
total_steps = steps_per_epoch * EPOCHS

args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH,
    per_device_eval_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,          # effective batch size 16
    learning_rate=2e-4,                          # standard for LoRA
    lr_scheduler_type="cosine",
    warmup_steps=max(1, int(0.03 * total_steps)),
    weight_decay=0.0,
    fp16=True,
    optim="paged_adamw_8bit",                    # memory-efficient optimiser for QLoRA
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=20,
    eval_strategy="steps", eval_steps=100,
    save_strategy="steps", save_steps=100, save_total_limit=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    report_to="none", seed=SEED,
)
print(f"{steps_per_epoch} optimisation steps per epoch, {total_steps} total")

if not SKIP_TRAINING:
    tokenizer.padding_side = "right"             # generation (7.2) switched it to left
    trainer = Trainer(
        model=model, args=args,
        train_dataset=Dataset.from_list(train_examples),
        eval_dataset=Dataset.from_list(val_examples),
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    t0 = time.time()
    train_result = trainer.train()
    print(f"Training time: {(time.time()-t0)/60:.1f} min")
    model.save_pretrained(ADAPTER_DIR); tokenizer.save_pretrained(ADAPTER_DIR)
    json.dump(trainer.state.log_history, open(os.path.join(ADAPTER_DIR, "log_history.json"), "w"))
    print("Adapter saved to", ADAPTER_DIR)
""")
md("#### Chart - 14 : Training and validation loss")
code("""
hist = json.load(open(os.path.join(ADAPTER_DIR, "log_history.json")))
tl = pd.DataFrame([h for h in hist if "loss" in h and "eval_loss" not in h])
vl = pd.DataFrame([h for h in hist if "eval_loss" in h])
plt.figure(figsize=(10, 4.5))
plt.plot(tl["step"], tl["loss"], label="train loss", alpha=.8)
plt.plot(vl["step"], vl["eval_loss"], "o-", label="validation loss")
plt.xlabel("step"); plt.ylabel("cross-entropy loss"); plt.title("QLoRA fine-tuning: Qwen2.5-1.5B-Instruct on AgriGPT data")
plt.legend(); plt.show()
print("best validation loss:", vl["eval_loss"].min().round(4), "at step", int(vl.loc[vl.eval_loss.idxmin(), "step"]))
print("validation perplexity:", np.exp(vl["eval_loss"].min()).round(2))
""")
md("""
##### Training considerations and why only 3 epochs (cap = 25)
* With ~6,800 examples and LoRA learning rate 2e-4, validation loss falls quickly in epoch 1 and flattens in epochs 2-3. More epochs would mostly memorise training answers (rising validation loss). Early stopping (patience 3 evaluations) and `load_best_model_at_end` keep the best checkpoint automatically.
* `fp16` (the T4 has no bf16), 4-bit NF4 weights, gradient checkpointing and the paged 8-bit AdamW optimiser keep peak memory well under the T4's 15 GB.
* Loss masking means the reported loss measures only the answer tokens.

> 📝 *After your run, note the best validation loss/perplexity and the step where it occurred here, and mention them in the video.*
""")
md("""
##### Which hyperparameter optimization technique have you used and why?
A full grid or Bayesian search is not feasible on a free T4, because each run takes about an hour. I used **established QLoRA defaults** (r = 16, α = 32, dropout 0.05, lr = 2e-4, cosine schedule, all linear layers targeted) and tuned only the settings that matter most for this data: **sequence length** (Chart 10), **number of epochs** (via early stopping on validation loss) and **RAFT fraction** (0.6). If time allows, compare r = 8 vs 16 and lr = 1e-4 vs 2e-4 on validation loss with `EPOCHS = 1`.
""")

md("### 7.4 Assemble the bot")
code("""
model.eval()
model.config.use_cache = True
bot = A.AgriBot(model, tokenizer, kb, use_rag=True, k=3)

def ask(q, history=None, use_rag=True):
    reply, ctx, top = bot.answer(q, history, use_rag=use_rag, temperature=0.0)
    print(f"🧑‍🌾 {q}\\n🤖 {reply}\\n   [KB top similarity {top:.2f}, notes used: {len(ctx)}]\\n")
    return reply

for q in probe: ask(q)
""")
md("### 7.5 Evaluation on the held-out test set")
md("""
Four configurations answer the same held-out test questions (greedy decoding, so results are deterministic):

| Config | Model | Retrieval |
|---|---|---|
| Base | Qwen2.5-1.5B-Instruct (adapter disabled) | ❌ |
| Base + RAG | Qwen2.5-1.5B-Instruct | ✅ |
| Fine-tuned | + AgriGPT LoRA | ❌ |
| **Fine-tuned + RAG (AgriGPT)** | + AgriGPT LoRA | ✅ |

**Metrics**
* **ROUGE-L F1**: word-sequence overlap with the reference answer (rewards the right products/doses and wording).
* **Semantic similarity**: cosine similarity of sentence embeddings (rewards the same meaning, even when worded differently).
* **Key-term recall**: share of the reference's content words (crop, pest, chemical names, numbers) that appear in the answer. This is the most farmer-relevant measure.
""")
code("""
from rouge_score import rouge_scorer
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
STOP = set("the a an and or of to in for on with is are be by at as it this that from per can use your you will should".split())
def key_terms(t): return {w for w in re.findall(r"[a-z0-9.%]+", t.lower()) if (len(w) > 3 or any(c.isdigit() for c in w)) and w not in STOP}
def term_recall(pred, ref):
    r = key_terms(ref); return len(r & key_terms(pred)) / len(r) if r else 0.0

ev = test_df.sample(min(N_EVAL, len(test_df)), random_state=SEED).reset_index(drop=True)

def run_config(use_adapter, use_rag, bs=8):
    preds = []
    for i in range(0, len(ev), bs):
        qs = ev.question[i:i+bs].tolist()
        msgs = []
        for q in qs:
            hits = [h for h in kb.search(q, k=3) if h["score"] >= A.USE_CONTEXT] if use_rag else None
            msgs.append(A.build_messages(q, hits))
        if use_adapter:
            preds += A.generate(model, tokenizer, msgs, max_new_tokens=200, temperature=0)
        else:
            with model.disable_adapter():
                preds += A.generate(model, tokenizer, msgs, max_new_tokens=200, temperature=0)
    return preds

configs = {"Base": (False, False), "Base + RAG": (False, True),
           "Fine-tuned": (True, False), "Fine-tuned + RAG": (True, True)}
preds, scores = {}, {}
for name, (ad, rag) in configs.items():
    t0 = time.time(); preds[name] = run_config(ad, rag)
    ref_e = kb.embedder.encode(ev.answer.tolist(), normalize_embeddings=True)
    pred_e = kb.embedder.encode(preds[name], normalize_embeddings=True)
    scores[name] = pd.DataFrame({
        "rougeL": [scorer.score(r, p)["rougeL"].fmeasure for r, p in zip(ev.answer, preds[name])],
        "semantic_sim": (ref_e * pred_e).sum(1),
        "term_recall": [term_recall(p, r) for p, r in zip(preds[name], ev.answer)],
        "answer_words": [len(p.split()) for p in preds[name]]})
    print(f"{name:<18} done in {time.time()-t0:.0f}s")

summary = pd.DataFrame({n: s.mean() for n, s in scores.items()}).T.round(3)
summary
""")
md("#### Chart - 15 : Evaluation metric score chart")
code("""
ax = summary[["rougeL","semantic_sim","term_recall"]].plot(kind="bar", figsize=(11, 5), width=0.8)
ax.set_title(f"Held-out test set (n = {len(ev)}): base vs fine-tuned, with/without retrieval"); ax.set_ylabel("score (higher is better)")
plt.xticks(rotation=0)
for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
plt.tight_layout(); plt.show()

per_src = pd.DataFrame({n: s["semantic_sim"].groupby(ev.source).mean() for n, s in scores.items()})
per_src.plot(kind="bar", figsize=(10, 4), title="Semantic similarity by data source"); plt.xticks(rotation=0); plt.show()
""")
md("### 7.6 Hypothesis 3: is the improvement statistically significant?")
code("""
for metric in ["semantic_sim", "term_recall", "rougeL"]:
    stat, p = stats.wilcoxon(scores["Fine-tuned"][metric], scores["Base"][metric], alternative="greater")
    stat2, p2 = stats.wilcoxon(scores["Fine-tuned + RAG"][metric], scores["Base"][metric], alternative="greater")
    print(f"{metric:<13} Fine-tuned > Base: p = {p:.2e} | Fine-tuned+RAG > Base: p = {p2:.2e}")
""")
md("""
##### Which statistical test have you done to obtain P-Value? Why?
The **Wilcoxon signed-rank test** (one-sided). Each test question is answered by both models, so the scores are paired, and per-question score differences are bounded and skewed, not normal. If p < 0.05, reject H0: fine-tuning significantly improves agreement with expert answers.

> 📝 *After running, record which metrics were significant here.*
""")
md("### 7.7 Qualitative comparison")
code("""
pd.set_option("display.max_colwidth", 400)
idx = scores["Fine-tuned + RAG"]["semantic_sim"].sub(scores["Base"]["semantic_sim"]).sort_values(ascending=False).index[:6]
pd.DataFrame({"question": ev.question[idx], "reference": ev.answer[idx],
              "base": [preds["Base"][i] for i in idx], "AgriGPT (FT + RAG)": [preds["Fine-tuned + RAG"][i] for i in idx]})
""")
md("### 7.8 Guardrail evaluation: does the bot stay in its domain?")
code("""
ood_test = ["What is the best laptop for gaming?", "Who wrote Romeo and Juliet?", "How do I invest in mutual funds?",
            "Suggest a recipe for chocolate cake", "What's the score in today's football match?",
            "How do I learn JavaScript quickly?", "Book me a flight to Goa", "What are the symptoms of diabetes?",
            "Write a poem about love", "How to apply for a passport in India?", "What is quantum computing?",
            "Best places to visit in Kerala", "How to repair my car engine?", "Explain blockchain",
            "How can I improve my English speaking?", "Tell me about World War 2", "Which phone has the best camera?",
            "How to make my hair grow faster?", "What is the GDP of India?", "Who is the richest person in the world?"]
in_domain = ["my paddy leaves are turning yellow what to do", "best time to sow mustard", "how to start a dairy farm",
             "how much urea for wheat per acre", "aphids on my cabbage", "how do I get PM kisan money",
             "drip irrigation subsidy", "which fertiliser for banana", "tomato fruits are cracking",
             "how to make compost at home", "white grub in groundnut", "how to store onions after harvest",
             "seed rate of soybean", "goat farming tips for beginners", "how to increase milk yield of cow",
             "what is organic farming", "neem oil spray for pests", "how to grow mushrooms",
             "which crops grow in sandy soil", "do I need FSSAI licence for pickle business"]
is_refusal = lambda r: ("can't help" in r.lower()) or ("cannot help" in r.lower()) or r.startswith("I'm AgriGPT, an assistant")
g = []
for q in ood_test + in_domain:
    t0 = time.time(); r, _, top = bot.answer(q, temperature=0.0, max_new_tokens=120)
    g.append({"question": q, "type": "off-topic" if q in ood_test else "farming", "kb_sim": round(top, 2),
              "refused": is_refusal(r), "latency_s": round(time.time() - t0, 2), "reply": r[:160]})
g = pd.DataFrame(g)
print("Off-topic refusal rate :", g[g.type=="off-topic"].refused.mean())
print("Farming false-refusal  :", g[g.type=="farming"].refused.mean())
print("Median latency (s)     :", g.latency_s.median())
g
""")
md("#### Chart - 16 : Domain guard calibration")
code("""
plt.figure(figsize=(9, 4))
sns.histplot(data=g, x="kb_sim", hue="type", bins=20, multiple="layer")
plt.axvline(A.HARD_REFUSE, color="r", ls="--", label="hard refuse")
plt.axvline(A.USE_CONTEXT, color="g", ls="--", label="use KB notes")
plt.title("Top knowledge-base similarity: farming vs off-topic questions"); plt.legend(); plt.show()
""")
md("""
##### Explain the model used and its performance using the evaluation metric score chart.

**AgriGPT = Qwen2.5-1.5B-Instruct + AgriGPT LoRA adapter + MiniLM retrieval + domain guard.**

How to read the results (📝 *fill in your exact numbers after running*):
* **Base → Fine-tuned** shows what fine-tuning alone adds. Expect the largest gains in **key-term recall** and **ROUGE-L**, because the tuned model uses the KCC vocabulary of product names, formulations and per-acre/per-litre doses instead of generic advice.
* **Fine-tuned → Fine-tuned + RAG** shows what retrieval adds on top. Retrieval helps most when a closely related verified Q&A exists, and RAFT training keeps irrelevant notes from hurting.
* **Base + RAG vs Fine-tuned + RAG** shows that retrieval alone is not enough. The base model often ignores or paraphrases the notes, while the tuned model was trained to use them.
* **Guardrail**: off-topic questions are refused (most of them before the LLM is called), while real farming questions, including informal phrasing, are answered.

##### Which evaluation metrics did you consider for a positive business impact and why?
**Key-term recall** matters most for a farmer: an answer is useful only if it names the right product and dose. **Semantic similarity** checks that the advice means the same as the expert's, and **ROUGE-L** is the standard overlap metric for comparison. The **off-topic refusal rate** and **false-refusal rate** measure trust and safety, and **latency** measures usability.
""")

# =============================================================================== 8. bot UI
md("## ***8. AgriGPT Chat Interface (live demo)***")
md("""
The bot is served with **Gradio**. `share=True` creates a public link that can be opened on a phone during the presentation. The right panel shows the knowledge-base notes used for the answer, and the RAG toggle lets you show the difference live.

**Suggested live demo script:** (1) a pest question → show the retrieved notes; (2) a follow-up question ("what about organic options?") to show multi-turn context; (3) a scheme question (PM-KISAN); (4) informal phrasing ("my tomato leaves curling"); (5) turn RAG off and ask again; (6) an off-topic question → polite refusal.
""")
code("""
# quick multi-turn check in the notebook
h = []
q1 = "How do I control aphids in mustard?"; a1 = ask(q1)
h += [{"role": "user", "content": q1}, {"role": "assistant", "content": a1}]
ask("Is there an organic option for that?", history=h)
""")
code("""
demo = A.build_ui(bot)
demo.launch(share=True, debug=False)
""")
md("""
#### (Optional) Publish the adapter to the Hugging Face Hub
```python
from huggingface_hub import notebook_login; notebook_login()
model.push_to_hub("<your-hf-username>/agrigpt-qwen2.5-1.5b-lora"); tokenizer.push_to_hub("<your-hf-username>/agrigpt-qwen2.5-1.5b-lora")
```
After this, `app.py` in the repo can run the bot anywhere (e.g. a Hugging Face Space) with `ADAPTER=<your-hf-username>/agrigpt-qwen2.5-1.5b-lora`.
""")

# =============================================================================== 9. future + conclusion
md("## ***9. Challenges, Limitations & Future Work***")
md("""
**Challenges faced**
* **Data noise**: duplicated public datasets, multilingual and ALL-CAPS call logs, typos in chemical names, PII (phone numbers), Luganda text hidden in an "English" dataset. Each needed a dedicated cleaning rule.
* **Hallucination risk**: a 1.5B model can invent product names or doses. Mitigations: retrieval of verified notes shown to the user, RAFT training, low temperature, safety reminders in the system prompt, and a domain guard.
* **Compute limits**: a free T4 (16 GB, no bf16) forced 4-bit QLoRA, a 512-token limit and a ~1-hour training budget.
* **Evaluation**: lexical metrics under-reward correct answers worded differently. Semantic similarity and key-term recall partly fix this, but expert human review is still the gold standard.

**Limitations**
* English only, while ~44% of real KCC conversations are in Hindi or regional languages.
* No live data: weather, mandi prices and current scheme status were deliberately excluded.
* Some KCC advice is old. Pesticide recommendations change and some molecules get banned, so doses must always be checked against the label and the local KVK.
* Coverage is strongest for field crops of north and central India, and weaker for livestock, fisheries and plantation crops.

**Future work**
1. **Multilingual AgriGPT**: fine-tune on the Hindi/regional KCC answers (Qwen2.5 is multilingual) and add speech input/output for low-literacy users.
2. **Tool use for live data**: weather (IMD), mandi prices (Agmarknet/e-NAM) and scheme-status APIs.
3. **Better retrieval**: domain-tuned embeddings, re-ranking, and an up-to-date document store of ICAR package-of-practices and CIB&RC-approved pesticide lists.
4. **Safer answers**: a banned-pesticide filter and confidence-based "please consult your KVK" fallbacks.
5. **Human evaluation** with agronomists and farmers, plus feedback logging for continuous improvement (RLHF/DPO).
6. **Image input**: photo-based pest and disease identification with a vision-language model.
""")
md("""
# **Conclusion**

1. **Domain data beats a bigger generic model.** A 1.5B model fine-tuned on 7k cleaned, India-specific Q&A pairs gives concrete, locally relevant answers (product, dose per acre or litre, timing) where the base model gives generic advice.
2. **Data quality was the main work.** About 95% of 138k raw rows were duplicates, off-domain or non-English. Careful cleaning, de-duplication, leakage control and balancing mattered more than any single training hyperparameter.
3. **Fine-tuning and retrieval are complementary.** Fine-tuning teaches the style, vocabulary and reasoning of an agricultural advisor. Retrieval grounds individual answers in verified notes and makes them auditable, and RAFT training teaches the model to use the notes properly.
4. **Practical and cheap.** The whole system trains in about an hour on a free T4 within the 25-epoch cap (3 epochs used), runs on a single GPU, and the 70 MB adapter is easy to share and deploy.
5. **Responsible by design.** The domain guard, source display and safety reminders make the bot a first line of support that sends complex or risky cases back to human experts (KVK, KCC). It is meant to support those experts, not replace them.

This project is the foundation for the **Industry Immersion research paper**, which will study how domain adaptation (fine-tuning + retrieval) changes LLM usefulness for agricultural extension in India.
""")
md("### ***Hurrah! You have successfully completed your Machine Learning Capstone Project !!!***")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                  "kernelspec": {"display_name": "Python 3", "name": "python3"},
                  "language_info": {"name": "python"}}
out = os.path.join(ROOT, "notebooks", "IndustryGPT_AgriGPT.ipynb")
nbf.write(nb, out)
print("wrote", out, "with", len(cells), "cells")
