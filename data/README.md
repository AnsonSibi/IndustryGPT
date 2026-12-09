# AgriGPT data card

| Source | What it is | Raw rows | Final rows | Licence / terms |
|---|---|---:|---:|---|
| `skylord/kcc-sample-110k` (Hugging Face) | Sample of the **Kisan Call Centre** call log (Govt. of India, originally published on data.gov.in): farmer query + expert answer + state, crop, season, query type | 109,500 | 4,724 | Government Open Data Licence – India (original KCC data) |
| `KisanVaani/agriculture-qa-english-only` (Hugging Face) | General agronomy Q&A | 22,615 | 929 | No licence stated on the dataset card, used for non-commercial education |
| `Mahesh2841/Agriculture` (Hugging Face) | Instruction-style agriculture Q&A | 5,916 | 1,463 | No licence stated on the dataset card, used for non-commercial education |
| `data/curated/india_agri_seed.jsonl` | 50 hand-written India-specific Q&A (schemes, seasons, IPM, fertilisers, food-business rules) | 50 | 50 | Written for this project |
| `data/curated/guardrail_examples.jsonl` | 18 off-topic refusals + 3 identity/greeting examples | 21 | 21 | Written for this project |
| **Total** | | **138,102** | **7,187** | |

## Files
* `raw/`: the downloaded source files (re-create with `python src/data_prep.py --download`)
* `processed/agri_qa_clean.csv`: final corpus with `question, answer, source, category, split`
* `processed/{train,val,test}.jsonl`: 6,783 / 233 / 171 rows
* `processed/cleaning_funnel.json`: row counts after every cleaning stage per source

## Cleaning pipeline (`src/data_prep.py`)
KCC domain filter (drop weather, market price, scheme-status and junk query types) → Unicode/whitespace normalisation → ALL-CAPS repair with acronym whitelist → typo dictionary → echoed-question removal → English-only filter (Devanagari, Hinglish, Luganda rejected) → phone-number / contact-request removal → exact de-dup (keep longest answer) → length filter → Q-A embedding relevance filter → cross-source de-dup → TF-IDF near-duplicate removal (cosine ≥ 0.9) → KCC balancing (≤1,200 per query type) → stratified split → embedding leakage guard (held-out question with cosine ≥ 0.92 to a train question is moved to train).

## Known limitations
* Some KCC answers keep informal wording, misspelled brand names or a few Punjabi/Hindi words.
* KCC advice spans 2009-2025, and some pesticide recommendations may be outdated. The bot tells users to verify against the label and the local KVK.
* KisanVaani/Mahesh2841 contain East-African content (cassava, Ugandan varieties). It is kept because the agronomy is general, but it is less relevant to Indian users.
