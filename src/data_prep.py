"""
AgriGPT - data collection & cleaning pipeline.

Builds one clean, de-duplicated agriculture Q&A corpus from four sources:
  1. KisanVaani/agriculture-qa-english-only   (Hugging Face, general farming Q&A)
  2. Mahesh2841/Agriculture                    (Hugging Face, instruction-style Q&A)
  3. skylord/kcc-sample-110k                   (Kisan Call Centre call logs, Govt. of India open data)
  4. data/curated/*.jsonl                      (hand-curated India-specific Q&A + guardrail examples)

Run:  python src/data_prep.py --raw data/raw --curated data/curated --out data/processed
"""
from __future__ import annotations

import argparse
import json
import os
import re
import unicodedata

import numpy as np
import pandas as pd

SEED = 42

HF_URLS = {
    "kisanvaani": "https://huggingface.co/datasets/KisanVaani/agriculture-qa-english-only/resolve/main/data/train-00000-of-00001.parquet",
    "mahesh": "https://huggingface.co/datasets/Mahesh2841/Agriculture/resolve/main/agricult_data.json",
    "kcc": "https://huggingface.co/datasets/skylord/kcc-sample-110k/resolve/main/data/train-00000-of-00001.parquet",
}
RAW_FILES = {
    "kisanvaani": "kisanvaani_agriculture_qa.parquet",
    "mahesh": "mahesh2841_agriculture.json",
    "kcc": "kcc_sample_110k.parquet",
}

# KCC query types that are time-sensitive (weather, prices, scheme status) or pure noise.
KCC_DROP_TYPES = {
    "Weather", "Market Information", "Government Schemes", "Sowing Time and Weather",
    "Training and Exposure Visits", "Credit", "Crop Insurance", "Soil Health Card",
}
KCC_MAX_PER_TYPE = 1200      # stop Plant Protection from dominating the corpus
KCC_MAX_TOTAL = 6000

ACRONYMS = ["NPK", "DAP", "MOP", "SSP", "NSKE", "KVK", "ICAR", "IPM", "PM", "EC", "WP", "SC", "SL",
            "WDG", "WG", "SG", "CS", "EW", "OD", "ZnSO4", "FeSO4", "MSP", "FYM", "PSB", "ULV", "FS"]

HINGLISH = {"hai", "hei", "kre", "kare", "karen", "kaise", "kya", "pani", "liye", "aur", "nahi",
            "chidkav", "dalein", "dale", "kab", "kitna", "bataye", "jankari", "khad", "fasal", "kheti",
            "rog", "dawa", "lagaye", "ki", "ka", "ke", "ko", "mein", "milakar", "millakar", "prati",
            "ltr", "beej", "upchar", "chhidkav", "rahi", "raha", "gya", "gaya", "se", "aap", "apne",
            "milega", "kanha", "kahan", "sampark", "samaprk", "karna", "chahiye", "hota", "hoti", "lag",
            "dawai", "upay", "bimari", "paudha", "patti", "ped", "gehu", "makka", "sarso", "dabbe", "ho"}
# Luganda (Ugandan) text appears in the Mahesh2841 / KisanVaani dumps; its noun-class prefixes are distinctive
LUGANDA = re.compile(r"^(oku|okw|eki|eky|ebi|eby|eri|ery|ama|obu|aba|omu|emi|ett|egg|ekk|enn|ebb|ezz|ensi|"
                     r"edda|kakasa|nti|nga|era|oba|ne|mu|ku|kya|bwe|lwa|ate|nnyo|kiyinza|liyinza)", re.I)

Q_PREFIX = re.compile(
    r"^(farmer\s+)?(is\s+)?(asking|asked|wants?|want|need|needs|query|tell\s+me|information|info|"
    r"details?)\s*(to\s+know\s+)?(about|regarding|for|on|of|abount)?\s*(the\s+)?(information\s+)?"
    r"(about|regarding|for|of|on)?\s*[:\-]?\s*", re.I)
A_PREFIX = [
    (re.compile(r"^(?:it\s+is\s+|farmer\s+is\s+|he\s+is\s+|we\s+)?(recommended|advised|suggested|told)\s+(?:him|her|them|the\s+farmer|farmer|to\s+farmer)?\s*(?:to\s+|for\s+|that\s+)?", re.I)),
]
ACTION_VERBS = {"spray", "apply", "use", "sow", "dip", "give", "treat", "grow", "irrigate", "mix", "remove",
                "cultivate", "do", "take", "plant", "install", "keep", "follow", "contact", "visit", "put",
                "feed", "add", "drench", "transplant", "maintain", "avoid", "go", "uproot", "destroy", "provide"}
TYPOS = {"spary": "spray", "spaying": "spraying", "afetr": "after", "goverment": "government",
         "ferros": "ferrous", "feeros": "ferrous", "fertilizer": "fertiliser", "insectiside": "insecticide",
         "fungiside": "fungicide", "pestiside": "pesticide", "plz": "please", "pls": "please",
         "ltr": "litre", "lit": "litre", "ltrs": "litres", "gm": "g", "gms": "g", "harmon": "hormone",
         "tubwel": "tubewell", "imizathyper": "imazethapyr", "imidachloropid": "imidacloprid",
         "imidachloprid": "imidacloprid", "sulpher": "sulphur", "potasium": "potassium",
         "recomended": "recommended", "reccomended": "recommended", "desease": "disease",
         "musterd": "mustard", "chillie": "chilli", "uria": "urea", "tricoderma": "trichoderma",
         "pamp": "pump", "lter": "litre", "liter": "litre", "liters": "litres"}
NON_INFORMATIVE = re.compile(r"^(?:it is (?:suggested|advised|recommended) to )?(?:visit|contact|consult|call|go to)\b", re.I)
PHONE = re.compile(r"\b\d{3,5}[-\s]?\d{6,8}\b|\b[6-9]\d{9}\b")


# --------------------------------------------------------------------------- loading
def download_raw(raw_dir: str) -> None:
    """Download the three public sources if they are not already on disk."""
    import urllib.request
    os.makedirs(raw_dir, exist_ok=True)
    for key, url in HF_URLS.items():
        path = os.path.join(raw_dir, RAW_FILES[key])
        if not os.path.exists(path):
            print(f"downloading {key} ...")
            urllib.request.urlretrieve(url, path)


def load_sources(raw_dir: str, curated_dir: str) -> dict[str, pd.DataFrame]:
    kv = pd.read_parquet(os.path.join(raw_dir, RAW_FILES["kisanvaani"]))
    kv = kv.rename(columns={"answers": "answer"})[["question", "answer"]]
    kv["source"], kv["category"] = "kisanvaani", "General agronomy"

    mh = pd.DataFrame(json.load(open(os.path.join(raw_dir, RAW_FILES["mahesh"]))))
    mh = mh.rename(columns={"input": "question", "response": "answer"})[["question", "answer"]]
    mh["source"], mh["category"] = "mahesh2841", "General agronomy"

    kcc = pd.read_parquet(os.path.join(raw_dir, RAW_FILES["kcc"]))
    kcc = kcc.rename(columns={"QueryText": "question", "KccAns": "answer"})
    kcc["QueryType"] = kcc["QueryType"].astype(str).str.strip()
    kcc["source"] = "kcc"
    kcc["category"] = kcc["QueryType"]

    cur = []
    for f in sorted(os.listdir(curated_dir)):
        if f.endswith(".jsonl"):
            cur += [json.loads(l) for l in open(os.path.join(curated_dir, f)) if l.strip()]
    cur = pd.DataFrame(cur)
    return {"kisanvaani": kv, "mahesh2841": mh, "kcc": kcc, "curated": cur}


# --------------------------------------------------------------------------- text cleaning
def normalize_ws(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+([,.;:?!%])", r"\1", s)          # "water ." -> "water."
    s = re.sub(r"([,;])(?=[A-Za-z])", r"\1 ", s)      # "rice,pls" -> "rice, pls"
    s = re.sub(r"([?.!]){2,}", r"\1", s)
    return s


def fix_case(s: str) -> str:
    """SHOUTED KCC TEXT -> sentence case, keeping agronomic acronyms."""
    letters = [c for c in s if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) / len(letters) < 0.7:
        return s
    s = s.lower()
    s = re.sub(r"(^|[.?!]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
    for ac in ACRONYMS:
        s = re.sub(rf"\b{re.escape(ac.lower())}\b", ac, s)
    return s


def is_english(s: str) -> bool:
    if not s.isascii():
        return False
    toks = re.findall(r"[a-z]+", s.lower())
    if not toks:
        return False
    if sum(t in HINGLISH for t in toks) / len(toks) >= 0.15:
        return False
    return sum(bool(LUGANDA.match(t)) for t in toks) / len(toks) < 0.35


def clean_question(q: str) -> str:
    q = normalize_ws(q)
    q = Q_PREFIX.sub("", q, count=1) if re.match(r"^(farmer|asking|asked|want|query|tell|information|info|need|detail)", q, re.I) else q
    q = fix_typos(fix_case(q))
    q = q.strip(" -:,.")
    if q:
        q = q[0].upper() + q[1:]
        if re.match(r"^(what|which|how|why|when|where|who|is|are|can|does|do|should|name|list)\b", q, re.I) and not q.endswith("?"):
            q += "?"
    return q


def fix_typos(s: str) -> str:
    return re.sub(r"\b[A-Za-z]+\b", lambda m: TYPOS.get(m.group(0).lower(), m.group(0)), s)


def clean_answer(a: str, q: str = "") -> str:
    a = fix_typos(fix_case(normalize_ws(a)))
    # drop an echoed question, e.g. "BANANA CROP: measures for ...: Spray ..."
    if q and len(q) > 10 and a.lower().startswith(q.lower().rstrip("?")):
        a = a[len(q.rstrip("?")):].lstrip(" :-?")
    m = A_PREFIX[0].match(a)
    if m:
        rest = a[m.end():]
        first = rest.split(" ", 1)[0].lower().strip(",.:")
        verb = {"told": "recommended"}.get(m.group(1).lower(), m.group(1).lower())
        a = f"It is {verb} to {rest[0].lower() + rest[1:]}" if first in ACTION_VERBS and rest else rest
    a = fix_typos(a).strip(" :-")
    if a:
        a = a[0].upper() + a[1:]
        if a[-1] not in ".!?)":
            a += "."
    return a


def qkey(q: str) -> str:
    return re.sub(r"[^a-z0-9]", "", q.lower())


# --------------------------------------------------------------------------- pipeline
def filter_kcc(kcc: pd.DataFrame) -> pd.DataFrame:
    k = kcc[~kcc["QueryType"].isin(KCC_DROP_TYPES)]
    k = k[~k["QueryType"].str.fullmatch(r"\d+")]                 # numeric junk codes: 0, 9999, 187 ...
    k = k[k["question"].notna() & k["answer"].notna()]
    k = k[k["answer"].map(is_english) & k["question"].map(is_english)]
    k = k[~k["question"].str.contains(r"\bweather\b|\brain(?:s|fall)?\b|mausam|\bprice|\brate of\b|\bmandi\b|\bbhav\b", case=False)]
    k = k[~k["answer"].str.contains(r"\bweather\b|\brain(?:s|fall)?\b|call\s*(?:back|later)|not\s+connected|wrong\s+number|"
                                    r"kindly\s+contact\s+nearest|contact\s+(?:your\s+)?(?:nearest|local)\s+",
                                    case=False)]
    return k


def qa_similarity(questions: list[str], answers: list[str],
                  model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    """Cosine similarity between each question and its own answer (sentence embeddings)."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    q = m.encode(questions, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    a = m.encode(answers, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    return (q * a).sum(axis=1)


def build(raw_dir: str, curated_dir: str, out_dir: str, near_dup_threshold: float = 0.9,
          qa_sim_threshold: float = 0.0) -> dict:
    srcs = load_sources(raw_dir, curated_dir)
    funnel = {s: {"raw": len(d)} for s, d in srcs.items()}

    srcs["kcc"] = filter_kcc(srcs["kcc"])
    funnel["kcc"]["after_domain_filter"] = len(srcs["kcc"])

    frames = []
    for name, d in srcs.items():
        d = d[["question", "answer", "source", "category"]].dropna(subset=["question", "answer"]).copy()
        if name != "curated":
            d["answer"] = [clean_answer(a, fix_case(normalize_ws(q))) for q, a in zip(d["question"], d["answer"])]
            d["question"] = d["question"].map(clean_question)
            d = d[~d["answer"].str.contains(PHONE) & ~d["question"].str.contains(PHONE)]   # no phone numbers
            d = d[d["question"].map(is_english) & d["answer"].map(is_english)]
            d = d[~d["answer"].str.contains(NON_INFORMATIVE)]
            d = d[~d["question"].str.contains(r"\bcont[ae]ct\b|\bphone\b|\bmobile\b|\baddress\b|\bno\.", case=False)]
        d["qkey"] = d["question"].map(qkey)
        d["answer_words"] = d["answer"].str.split().str.len()
        # exact duplicates: same normalised question -> keep the most informative (longest) answer
        d = d.sort_values("answer_words", ascending=False).drop_duplicates("qkey")
        funnel[name]["after_exact_dedup"] = len(d)
        if name != "curated":
            min_words = 6 if name == "kcc" else 4
            d = d[(d["answer_words"] >= min_words) & (d["answer_words"] <= 250)]
            d = d[d["question"].str.split().str.len() >= 2]
        funnel[name]["after_length_filter"] = len(d)
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)

    # semantic relevance filter: drop pairs whose answer does not address the question
    df["qa_sim"] = qa_similarity(df["question"].tolist(), df["answer"].tolist())
    keep = (df["source"] == "curated") | (df["qa_sim"] >= qa_sim_threshold)
    for name in srcs:
        funnel[name]["after_relevance_filter"] = int((keep & (df.source == name)).sum())
    df = df[keep]

    # cross-source exact duplicates (KisanVaani and Mahesh2841 overlap heavily); curated wins
    prio = {"curated": 0, "kcc": 1, "mahesh2841": 2, "kisanvaani": 3}
    df["prio"] = df["source"].map(prio)
    df = df.sort_values(["prio", "answer_words"], ascending=[True, False]).drop_duplicates("qkey")

    # near-duplicate removal with TF-IDF cosine similarity on the question text
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neighbors import NearestNeighbors
    df = df.reset_index(drop=True)
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2).fit_transform(df["question"].str.lower())
    nn = NearestNeighbors(radius=1 - near_dup_threshold, metric="cosine").fit(X)
    _, idx = nn.radius_neighbors(X)
    drop = set()
    for i, neigh in enumerate(idx):            # df is already sorted by priority, so keep the first seen
        if i in drop:
            continue
        for j in neigh:
            if j > i and df.at[j, "source"] != "curated":
                drop.add(j)
    df = df.drop(index=list(drop))

    # balance KCC: cap each query type so Plant Protection doesn't swamp everything
    kcc = df[df.source == "kcc"]
    kcc = kcc.sample(frac=1, random_state=SEED).groupby("category").head(KCC_MAX_PER_TYPE)
    if len(kcc) > KCC_MAX_TOTAL:
        kcc = kcc.sample(KCC_MAX_TOTAL, random_state=SEED)
    df = pd.concat([df[df.source != "kcc"], kcc], ignore_index=True)

    for name in srcs:
        funnel[name]["final"] = int((df.source == name).sum())

    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df = df[["question", "answer", "source", "category"]]

    # splits: guardrail + curated rows always go to train; test/val stratified by source
    rng = np.random.default_rng(SEED)
    df["split"] = "train"
    for s in ["kisanvaani", "mahesh2841", "kcc"]:
        ids = df.index[df.source == s].to_numpy().copy()
        rng.shuffle(ids)
        n_test = int(round(len(ids) * 0.03))
        n_val = int(round(len(ids) * 0.04))
        df.loc[ids[:n_test], "split"] = "test"
        df.loc[ids[n_test:n_test + n_val], "split"] = "val"

    # leakage guard: a val/test question that is a paraphrase of a train question goes back to train
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    tr = df.index[df.split == "train"]
    ho = df.index[df.split != "train"]
    E_tr = enc.encode(df.loc[tr, "question"].tolist(), batch_size=128, normalize_embeddings=True)
    E_ho = enc.encode(df.loc[ho, "question"].tolist(), batch_size=128, normalize_embeddings=True)
    leaked = ho[(E_ho @ E_tr.T).max(axis=1) >= 0.92]
    df.loc[leaked, "split"] = "train"
    funnel["_leakage_moved_to_train"] = int(len(leaked))

    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "agri_qa_clean.csv"), index=False)
    for split in ["train", "val", "test"]:
        part = df[df.split == split]
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w") as f:
            for r in part.itertuples():
                f.write(json.dumps({"question": r.question, "answer": r.answer,
                                    "source": r.source, "category": r.category}, ensure_ascii=False) + "\n")
    json.dump(funnel, open(os.path.join(out_dir, "cleaning_funnel.json"), "w"), indent=2)
    return {"df": df, "funnel": funnel}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--curated", default="data/curated")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        download_raw(a.raw)
    res = build(a.raw, a.curated, a.out)
    print(json.dumps(res["funnel"], indent=2))
    print(res["df"].groupby(["split", "source"]).size().unstack(fill_value=0))
