"""
============================================================================
AI Skill Demand and the Wage Premium: Evidence from Online Job Postings
============================================================================

Replication code for:
    Yu-Lung Chen (2026). "AI Skill Demand and the Wage Premium: Evidence from
    Online Job Postings." M.A. Thesis, New York University.

This single file reproduces the full empirical pipeline: from raw LinkUp
postings (Dewey Data) and ACS microdata (IPUMS USA) to all tables in the paper.

Pipeline overview (matches paper sections):
    Section 1.  Setup, paths, AI keyword dictionary
    Section 2.  Join postings with descriptions   
    Section 3.  Join O*NET taxonomy               
    Section 4.  AI demand measures                
                  4a. Keyword rate                
                  4b. TF-IDF cosine v3            
                  4c. Sentence-level max cosine   
    Section 5.  Measure validation                
    Section 6.  SOC x year panel                  
    Section 7.  Build ACS regression sample       
    Section 8.  Identification diagnostics        
    Section 9.  Main regressions
                  9a. Main wage premium           
                  9b. Heterogeneity               
                  9c. Within-occupation dispersion
                  9d. Quantile regression         
                  9e. Alternative specifications  
    Section 10. Appendix tables
                 10a. Timing robustness           
                 10b. Variance decomposition      
                 10c. SOC2 means                  
                 10d. Sent-max robustness         

Data sources (acquire separately; see README.md):
    - LinkUp postings via Dewey Data 
    - ACS microdata via IPUMS USA
    - O*NET 30.1 (Skills, Abilities, Work Activities)
    - AIOE benchmark (Felten, Raj, and Seamans 2021)

Author: Yu-Lung Chen
============================================================================
"""

import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.formula.api as smf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# Section 1. Setup, paths, AI keyword dictionary
# ============================================================================

# ---- Paths -----------------------------------------------------------------
# Edit DATA_ROOT to point to your local copy of the data directory.
DATA_ROOT = Path("./data")

# Raw inputs (acquired separately; see README.md for sources)
DEWEY_RECORDS_DIR      = DATA_ROOT / "raw" / "dewey" / "records"
DEWEY_DESCRIPTIONS_DIR = DATA_ROOT / "raw" / "dewey" / "descriptions"
ACS_CSV                = DATA_ROOT / "raw" / "ipums" / "usa_00002.csv"
OCC_SOC_CROSSWALK      = DATA_ROOT / "raw" / "crosswalks" / "occ_occsoc_crosswalk_2000_onward_without_code_descriptions.csv"
ONET_DIR               = DATA_ROOT / "raw" / "onet"
AIOE_XLSX              = DATA_ROOT / "raw" / "external" / "AIOE_DataAppendix.xlsx"

# Intermediate outputs
INTERIM_DIR            = DATA_ROOT / "interim"
JOINED_RAW_PARQUET     = INTERIM_DIR / "joined_raw.parquet"
DF_ONET_PARQUET        = INTERIM_DIR / "df_onet.parquet"
DF_KEYWORD_PARQUET     = INTERIM_DIR / "df_keyword.parquet"
DF_TFIDF_V3_PARQUET    = INTERIM_DIR / "df_tfidf_cosine_v3.parquet"
DF_SENT_MAX_PARQUET    = INTERIM_DIR / "df_sent_max_cosine.parquet"
DF_SOC_PANEL_PARQUET   = INTERIM_DIR / "df_soc_panel.parquet"
ONET_INDICES_PARQUET   = INTERIM_DIR / "onet_indices.parquet"

# Final regression sample
PROCESSED_DIR          = DATA_ROOT / "processed"
DF_ACS_REG_PARQUET     = PROCESSED_DIR / "df_acs_reg.parquet"

# Result outputs
RESULTS_DIR            = Path("./results")
TABLES_DIR             = RESULTS_DIR / "tables"
FIGURES_DIR            = RESULTS_DIR / "figures"

# Estimation parameters (paper section 4)
CLUSTER_VAR    = "occ_code"   # six-digit SOC for cluster-robust SEs
WEIGHT_VAR     = "PERWT"      # IPUMS person weight
BASELINE_YEAR  = 2020         # year for time-invariant AI demand measure
QUANTILE_N     = 500_000      # subsample size for quantile regressions (paper section 5.4)
RANDOM_SEED    = 20260509


# ---- AI keyword dictionary (paper Appendix A, 54 terms) --------------------
# Sources: ESCO digital-skills taxonomy; Acemoglu et al. (2022); Alekseeva et
# al. (2021). Excluded terms (false positives, see paper Appendix A footnote):
#   transformer (electrical engineering), rpa (medical), fine-tune (hairdressing),
#   torch (welding), caffe (cafeteria), tokenization (blockchain), llm (university),
#   ml, nn (ambiguous abbreviations).

AI_KEYWORDS = [
    # Panel A. Core AI concepts (ESCO)
    "artificial intelligence", "machine learning", "deep learning",
    "computer vision", "natural language processing", "large language model",
    "generative ai", "neural network", "neural networks",
    "data mining", "predictive analytics", "reinforcement learning",
    "autonomous systems", "cognitive computing", "machine vision",
    # Panel B. Specific methods and applications
    "automatic speech recognition", "chatbot", "computational linguistics",
    "decision trees", "gradient boosting", "ibm watson",
    "image recognition", "latent dirichlet allocation", "latent semantic analysis",
    "machine translation", "natural language toolkit", "object recognition",
    "object tracking", "opinion mining", "pattern recognition",
    "predictive models", "random forests", "recommender systems",
    "semi-supervised learning", "sentiment analysis", "sentiment classification",
    "supervised learning", "support vector machines", "text mining",
    "text to speech", "unsupervised learning", "virtual agents",
    "word2vec", "nltk", "opencv",
    # Panel C. Software libraries and frameworks
    "tensorflow", "pytorch", "keras",
    "xgboost", "scikit-learn",
]


# ---- TF-IDF reference document (paper Appendix B, version v3 = primary) ----
# This is the application-layer reference document used in the main analysis.
# Each clause anchors a capability application to an "AI-" prefix so that no
# token is shared with generic business vocabulary unless it co-occurs with
# the AI marker (see paper Appendix B for design rationale).

AI_REFERENCE_V3 = (
    "Use AI-powered tools and AI-assisted software to complete daily tasks. "
    "Apply AI-based generative models and AI-assisted large language models "
    "such as ChatGPT and Copilot for AI-powered drafting, AI-assisted "
    "summarization, and AI-based decision support. Leverage AI-powered "
    "predictive analytics, AI-assisted forecasting, and AI-based pattern "
    "recognition. Use AI-powered image recognition, AI-based speech "
    "recognition, AI-assisted natural language understanding, and AI-based "
    "recommender systems. Operate AI-powered automation pipelines, "
    "AI-assisted workflow systems, and AI-based monitoring tools. Interpret "
    "AI-generated outputs and translate AI-assisted insights into actionable "
    "decisions in a professional context."
)


# ---- Helper functions ------------------------------------------------------

def format_soc(code):
    """Convert raw OCCSOC code into standard SOC format: XX-XXXX.00.
    Return None if the code is invalid or contains 'X'."""
    s = str(code).strip()
    if "X" in s.upper():
        return None
    if len(s) == 6 and s.isdigit():
        return f"{s[:2]}-{s[2:6]}.00"
    return None


def winsorize(s, upper=0.99):
    """Top-coding at the upper percentile (paper section 4: AI demand
    winsorized at p99 before standardization)."""
    cap = s.quantile(upper)
    return s.clip(upper=cap)


def standardize(s):
    """Z-score standardization. Used to put AI demand on a per-SD scale
    (paper section 4: 'beta per standard deviation of AI demand')."""
    return (s - s.mean()) / s.std()


def stars(p):
    """Significance stars per the paper's convention."""
    if p < 0.01: return "***"
    if p < 0.05: return "**"
    if p < 0.10: return "*"
    return ""


def clean_text(text):
    """Lower-case, strip HTML tags, collapse whitespace.
    Applied to job descriptions before keyword matching and TF-IDF."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)             # strip HTML
    text = re.sub(r"[^\x20-\x7e]", " ", text)        # non-printing chars
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ============================================================================
# Section 2. Join postings with descriptions (paper section 2.1)
# ============================================================================
# Input:  DEWEY_RECORDS_DIR (monthly parquet partitions of posting metadata)
#         DEWEY_DESCRIPTIONS_DIR (job-description text keyed on job_hash)
# Output: JOINED_RAW_PARQUET (one row per posting, with cleaned description)
# ============================================================================

def join_postings_descriptions():
    """Join the LinkUp records table with the descriptions table on job_hash.
    Drops postings with missing occupation code, missing posting date, or
    empty job description (paper section 2.1)."""

    # Load all monthly record partitions
    record_files = sorted(DEWEY_RECORDS_DIR.glob("*.parquet"))
    print(f"Loading {len(record_files)} record partitions...")
    records = pd.concat(
        [pd.read_parquet(f) for f in record_files],
        ignore_index=True,
    )
    print(f"  -> {len(records):,} raw records")

    # Drop records with missing occupation, posting date, or job_hash
    records = records.dropna(subset=["job_hash", "onet", "posting_date"])
    print(f"  -> {len(records):,} after dropping missing key fields")

    # Truncate the eight-digit O*NET-SOC to the six-digit BLS SOC root used
    # by the IPUMS ACS (paper section 2.1 footnote 1)
    records["occ_code"] = records["onet"].astype(str).str[:7] + ".00"
    records = records[records["occ_code"].apply(format_soc).notna()]

    # Load descriptions and merge
    desc_files = sorted(DEWEY_DESCRIPTIONS_DIR.glob("*.parquet"))
    print(f"Loading {len(desc_files)} description partitions...")
    descs = pd.concat(
        [pd.read_parquet(f) for f in desc_files],
        ignore_index=True,
    )
    descs = descs.dropna(subset=["job_hash", "description"])
    descs["description_clean"] = descs["description"].apply(clean_text)
    descs = descs[descs["description_clean"].str.len() > 0]
    print(f"  -> {len(descs):,} non-empty descriptions")

    df = records.merge(
        descs[["job_hash", "description_clean"]],
        on="job_hash",
        how="inner",
    )
    print(f"Joined: {len(df):,} postings")

    # Year for panel construction
    df["year"] = pd.to_datetime(df["posting_date"]).dt.year
    df = df[df["year"].between(2020, 2025)]
    print(f"After 2020-2025 restriction: {len(df):,}")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(JOINED_RAW_PARQUET, index=False)
    print(f"Saved to: {JOINED_RAW_PARQUET}")
    return df


# ============================================================================
# Section 3. Join O*NET taxonomy (paper section 2.3)
# ============================================================================
# Attaches occupation titles and SOC major group from O*NET. The O*NET task
# indices used in the regressions are constructed separately in Section 6
# below, since they require the full O*NET descriptor files.
# ============================================================================

def join_onet_taxonomy():
    """Attach occupation titles and SOC major group to each posting."""
    df = pd.read_parquet(JOINED_RAW_PARQUET)
    print(f"Loaded {len(df):,} postings")

    occ_data = pd.read_csv(
        ONET_DIR / "Occupation_Data.txt",
        sep="\t",
        usecols=["O*NET-SOC Code", "Title"],
    )
    occ_data.columns = ["occ_code", "occ_title"]

    df = df.merge(occ_data, on="occ_code", how="left")
    df["soc2"] = df["occ_code"].str[:2]   # two-digit SOC major group

    df.to_parquet(DF_ONET_PARQUET, index=False)
    print(f"Saved to: {DF_ONET_PARQUET}")
    return df

# ============================================================================
# Section 4. AI demand measures (paper section 3)
# ============================================================================
# Three measures of AI demand are constructed from the same posting corpus:
#
#   4a. Keyword rate            (paper section 3.1, eq. 1)
#         Binary detector: posting either mentions an AI keyword or not.
#         Transparent dictionary-based benchmark.
#
#   4b. TF-IDF cosine v3        (paper section 3.2, eq. 2; PRIMARY MEASURE)
#         Continuous similarity between full posting and AI reference doc.
#         Best AIOE correlation (0.50) and known-group ratio (4.5x).
#
#   4c. Sentence-level max      (paper section 3.3, eq. 3)
#         Cosine of the most AI-similar sentence within each posting.
#         Robustness measure; correlated with TF-IDF cosine at r = 0.81.
# ============================================================================


# ----- 4a. Keyword rate -----------------------------------------------------

def build_keyword_rate():
    """Flag each posting as AI-related if its description contains at least
    one of the 54 AI keywords (paper section 3.1, eq. 1).

    The occupation-year keyword rate (Section 6) is the cell mean of this
    binary indicator."""

    df = pd.read_parquet(DF_ONET_PARQUET)
    print(f"Loaded {len(df):,} postings")

    # Compile a single regex for case-insensitive whole-word matching
    pattern = r"\b(" + "|".join(re.escape(k) for k in AI_KEYWORDS) + r")\b"
    regex = re.compile(pattern, flags=re.IGNORECASE)

    df["ai_keyword"] = df["description_clean"].apply(
        lambda t: int(bool(regex.search(t))) if isinstance(t, str) else 0
    )

    rate = df["ai_keyword"].mean()
    print(f"Corpus-wide AI keyword rate: {rate:.4f}  ({df['ai_keyword'].sum():,} postings)")

    df.to_parquet(DF_KEYWORD_PARQUET, index=False)
    print(f"Saved to: {DF_KEYWORD_PARQUET}")
    return df


# ----- 4b. TF-IDF cosine v3 (PRIMARY MEASURE) -------------------------------

def build_tfidf_cosine_v3():
    """Posting-level TF-IDF cosine similarity to the AI reference document
    (paper section 3.2, eq. 2). This is the primary AI demand measure used
    throughout the empirical analysis.

    The reference document (AI_REFERENCE_V3) is documented in paper Appendix B.
    TF-IDF weights are computed on the full posting corpus, so the IDF
    component reflects within-corpus rarity."""

    df = pd.read_parquet(DF_KEYWORD_PARQUET)
    print(f"Loaded {len(df):,} postings")

    texts = df["description_clean"].tolist()
    print("Fitting TF-IDF vectorizer on the full corpus...")

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),       # unigrams + bigrams
        min_df=10,                # ignore terms appearing in <10 postings
        max_df=0.95,              # ignore terms in >95% of postings (boilerplate)
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts)
    print(f"  -> TF-IDF matrix: {X.shape}")

    # Embed the reference document in the same vector space
    ref_vec = vectorizer.transform([AI_REFERENCE_V3])

    # Cosine similarity is dot product of L2-normalized vectors. The TF-IDF
    # vectorizer in scikit-learn already L2-normalizes by default.
    sims = cosine_similarity(X, ref_vec).flatten()
    df["cosine_v3"] = sims
    print(f"Cosine v3: mean = {sims.mean():.4f}, max = {sims.max():.4f}")

    df.to_parquet(DF_TFIDF_V3_PARQUET, index=False)
    print(f"Saved to: {DF_TFIDF_V3_PARQUET}")
    return df


# ----- 4c. Sentence-level max cosine ----------------------------------------

def build_sent_max_cosine():
    """For each posting, compute the cosine similarity to the AI reference
    document of every sentence, then retain the maximum (paper section 3.3,
    eq. 3).

    Rationale: AI requirements often occupy only a small portion of an
    otherwise non-AI job description; averaging dilutes the AI content
    toward zero, so the maximum is more informative."""

    df = pd.read_parquet(DF_TFIDF_V3_PARQUET)
    print(f"Loaded {len(df):,} postings")

    # Rule-based sentence boundary detector
    sent_split = re.compile(r"(?<=[.!?])\s+")

    # Fit a fresh TF-IDF on sentences (different DF distribution than postings)
    print("Segmenting postings into sentences...")
    all_sentences = []
    posting_ranges = []   # (start_idx, end_idx) for sentences of each posting
    cursor = 0
    for text in df["description_clean"]:
        sents = [s for s in sent_split.split(text) if len(s.strip()) > 0]
        if len(sents) == 0:
            sents = [text]
        all_sentences.extend(sents)
        posting_ranges.append((cursor, cursor + len(sents)))
        cursor += len(sents)
    print(f"  -> {len(all_sentences):,} sentences across {len(df):,} postings")

    print("Fitting sentence-level TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=10,
        max_df=0.95,
        sublinear_tf=True,
    )
    S = vectorizer.fit_transform(all_sentences)
    ref_vec = vectorizer.transform([AI_REFERENCE_V3])

    print("Computing sentence-level cosine similarities...")
    sent_sims = cosine_similarity(S, ref_vec).flatten()

    # Take the max over sentences within each posting
    max_sims = np.zeros(len(df))
    for i, (a, b) in enumerate(posting_ranges):
        max_sims[i] = sent_sims[a:b].max() if b > a else 0.0
    df["sent_max"] = max_sims

    print(f"Sent-max: mean = {max_sims.mean():.4f}, max = {max_sims.max():.4f}")
    print(f"Corr(cosine_v3, sent_max) at posting level: "
          f"{df[['cosine_v3', 'sent_max']].corr().iloc[0, 1]:.3f}")

    df.to_parquet(DF_SENT_MAX_PARQUET, index=False)
    print(f"Saved to: {DF_SENT_MAX_PARQUET}")
    return df

# ============================================================================
# Section 5. Measure validation (paper section 3.4, Tables 1-2)
# ============================================================================
# Three validation criteria are reported for each AI demand measure:
#   - Face validity: top/bottom occupations by AI demand          (Table 1)
#   - External validity: rank correlation with the AIOE benchmark (Table 2)
#   - Discriminant validity: known-group discrimination ratio     (Table 2)
# ============================================================================

def validate_measures():
    """Reproduce paper Tables 1 and 2."""

    df = pd.read_parquet(DF_SENT_MAX_PARQUET)
    print(f"Loaded {len(df):,} postings with all three measures")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ----- Table 1: top/bottom occupations by AI demand ---------------------
    occ_means = (
        df.groupby(["occ_code", "occ_title"])
          .agg(cosine_v3=("cosine_v3", "mean"),
               sent_max=("sent_max",   "mean"),
               n_postings=("job_hash", "count"))
          .reset_index()
    )
    # Restrict to occupations with non-trivial posting counts
    occ_means = occ_means[occ_means["n_postings"] >= 100]

    top10 = occ_means.nlargest(10, "cosine_v3").copy()
    bot4  = occ_means.nsmallest(4,  "cosine_v3").copy()
    table_1 = pd.concat(
        [top10.assign(panel="A. Top 10 occupations"),
         bot4 .assign(panel="B. Bottom 4 occupations")],
        ignore_index=True,
    )[["panel", "occ_code", "occ_title", "cosine_v3", "sent_max"]]

    table_1.to_csv(TABLES_DIR / "table_01_top_bottom_occupations.csv", index=False)
    print(f"Table 1 saved: {len(table_1)} rows")

    # ----- Table 2: AIOE correlation + known-group discrimination -----------
    # External validity: rank correlation against AIOE benchmark
    aioe = pd.read_excel(AIOE_XLSX)
    # AIOE replication file uses 'SOC' as the six-digit occupation code column
    aioe = aioe.rename(columns={"SOC": "occ_code", "AIOE": "aioe"})
    aioe["occ_code"] = aioe["occ_code"].astype(str).apply(format_soc)
    aioe = aioe.dropna(subset=["occ_code", "aioe"])

    merged = occ_means.merge(aioe[["occ_code", "aioe"]], on="occ_code", how="inner")
    print(f"AIOE merge: {len(merged):,} occupations matched")

    # Add keyword rate at the occupation level for Table 2
    occ_kw = df.groupby("occ_code")["ai_keyword"].mean().rename("keyword_rate")
    merged = merged.merge(occ_kw, on="occ_code", how="left")

    aioe_corr_keyword  = merged["aioe"].corr(merged["keyword_rate"], method="spearman")
    aioe_corr_cosine   = merged["aioe"].corr(merged["cosine_v3"],    method="spearman")
    aioe_corr_sent_max = merged["aioe"].corr(merged["sent_max"],     method="spearman")

    # Discriminant validity: known-group discrimination ratio
    # AI-positive group = postings with explicit AI-tool references
    AI_POSITIVE_TERMS = [
        "chatgpt", "generative ai", "copilot", "prompt engineering",
        "gpt-4", "gpt-3", "claude", "gemini", "llama",
    ]
    pos_pattern = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in AI_POSITIVE_TERMS) + r")\b",
        flags=re.IGNORECASE,
    )
    df["is_ai_positive"] = df["description_clean"].apply(
        lambda t: bool(pos_pattern.search(t)) if isinstance(t, str) else False
    )
    n_pos = df["is_ai_positive"].sum()
    print(f"AI-positive group: {n_pos:,} postings ({100*n_pos/len(df):.2f}% of corpus)")

    def discrimination_ratio(measure):
        pos_mean = df.loc[df["is_ai_positive"],  measure].mean()
        neg_mean = df.loc[~df["is_ai_positive"], measure].mean()
        return pos_mean / neg_mean if neg_mean > 0 else np.nan

    disc_cosine   = discrimination_ratio("cosine_v3")
    disc_sent_max = discrimination_ratio("sent_max")

    table_2 = pd.DataFrame({
        "criterion": ["AIOE rank correlation", "Known-group discrimination ratio"],
        "Keyword":   [f"{aioe_corr_keyword:.2f}",  "—"],
        "Cosine v3": [f"{aioe_corr_cosine:.2f}",   f"{disc_cosine:.1f}x"],
        "Sent. Max": [f"{aioe_corr_sent_max:.2f}", f"{disc_sent_max:.1f}x"],
    })
    table_2.to_csv(TABLES_DIR / "table_02_measure_validation.csv", index=False)
    print(f"Table 2 saved")
    print(table_2.to_string(index=False))


# ============================================================================
# Section 6. SOC x year panel (paper section 3.4)
# ============================================================================
# Aggregate posting-level measures to the (occupation, year) cell level. This
# panel is the input to:
#   - Section 7 (merged onto the ACS individual sample for the wage regressions)
#   - Section 9c (within-occupation dispersion regressions)
#   - Appendix F Table 14 (SOC2 means)
# ============================================================================

def build_soc_year_panel():
    """Aggregate posting-level measures to (occupation, year) cell means."""

    df = pd.read_parquet(DF_SENT_MAX_PARQUET)
    print(f"Loaded {len(df):,} postings")

    panel = (
        df.groupby(["occ_code", "year"])
          .agg(ai_keyword=("ai_keyword", "mean"),
               cosine_v3=("cosine_v3",   "mean"),
               sent_max=("sent_max",     "mean"),
               n_postings=("job_hash",   "count"))
          .reset_index()
    )
    panel["soc2"] = panel["occ_code"].str[:2]
    panel["log_n_postings"] = np.log(panel["n_postings"])
    print(f"SOC x year panel: {len(panel):,} cells "
          f"({panel['occ_code'].nunique():,} occupations x {panel['year'].nunique()} years)")

    # 2020 baseline measure (held fixed across the sample period; paper section 4)
    baseline = (
        panel[panel["year"] == BASELINE_YEAR]
        [["occ_code", "ai_keyword", "cosine_v3", "sent_max"]]
        .rename(columns={
            "ai_keyword": "ai_keyword_2020",
            "cosine_v3":  "cosine_v3_2020",
            "sent_max":   "sent_max_2020",
        })
    )
    panel = panel.merge(baseline, on="occ_code", how="left")

    # Three-year rolling mean of the lagged measure (paper Appendix D)
    panel = panel.sort_values(["occ_code", "year"])
    for col in ["ai_keyword", "cosine_v3", "sent_max"]:
        panel[f"{col}_lag1"] = panel.groupby("occ_code")[col].shift(1)
        panel[f"{col}_3yr_rolling"] = (
            panel.groupby("occ_code")[col]
                 .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        )

    panel.to_parquet(DF_SOC_PANEL_PARQUET, index=False)
    print(f"Saved to: {DF_SOC_PANEL_PARQUET}")
    return panel


# ============================================================================
# Section 7. Build ACS regression sample (paper section 2.2)
# ============================================================================
# Apply ACS sample restrictions, crosswalk OCC -> six-digit SOC, construct
# the dependent variable and Mincer covariates, merge in O*NET task indices
# and the SOC x year AI demand panel.
# ============================================================================

def build_onet_task_indices():
    """Construct three O*NET task-content indices at the six-digit SOC level
    (paper section 2.3): a Skills index, an Abilities index, and a Work
    Activities index. Each is the unweighted mean of the Level rating across
    descriptor elements within a six-digit SOC."""

    indices = {}
    for descriptor, fname in [
        ("skill",    "Skills.txt"),
        ("ability",  "Abilities.txt"),
        ("activity", "Work Activities.txt"),
    ]:
        d = pd.read_csv(ONET_DIR / fname, sep="\t")
        d = d[d["Scale ID"] == "LV"]                # Level ratings only
        d.columns = [c.strip() for c in d.columns]
        d = d.rename(columns={"O*NET-SOC Code": "onet_soc", "Data Value": "lv"})
        d["occ_code"] = d["onet_soc"].astype(str).str[:7] + ".00"

        idx = d.groupby("occ_code")["lv"].mean().rename(f"index_{descriptor}")
        indices[descriptor] = idx

    onet_idx = pd.concat(indices.values(), axis=1).reset_index()
    onet_idx.to_parquet(ONET_INDICES_PARQUET, index=False)
    print(f"O*NET indices: {len(onet_idx):,} occupations x 3 descriptors")
    print(f"Saved to: {ONET_INDICES_PARQUET}")
    return onet_idx


def build_acs_regression_sample():
    """Build the individual-level ACS regression panel and merge in the
    O*NET task indices and the AI demand measures (paper section 2.2)."""

    # ----- ACS-to-SOC crosswalk ---------------------------------------------
    crosswalk = pd.read_csv(OCC_SOC_CROSSWALK, encoding="latin1")
    cw = crosswalk[["2018 ACS/PRCS OCC code", "2018 Onward ACS/PRCS"]].copy()
    cw.columns = ["OCC", "OCCSOC"]
    cw = cw.dropna(subset=["OCC", "OCCSOC"])
    cw = cw[cw["OCC"].astype(str).str.match(r"^\d+\.?0*$")]
    cw["OCC"] = cw["OCC"].astype(float).astype(int)
    cw["occ_code"] = cw["OCCSOC"].apply(format_soc)
    cw = cw.dropna(subset=["occ_code"])[["OCC", "occ_code"]].drop_duplicates()
    print(f"ACS-to-SOC crosswalk: {len(cw):,} valid mappings")

    # ----- ACS individual data ----------------------------------------------
    print(f"Loading ACS data from {ACS_CSV}...")
    df = pd.read_csv(ACS_CSV)

    # Sample restrictions (paper section 2.2)
    df = df[
        (df["YEAR"].between(2021, 2024)) &
        (df["AGE"].between(18, 65)) &
        (df["INCWAGE"] > 0) &
        (df["INCWAGE"] < 999998) &       # exclude IPUMS sentinel codes
        (df["OCC"] > 0) &
        (df["GQ"].isin([1, 2]))           # households + non-institutional GQ
    ].copy()
    print(f"After sample restrictions: {len(df):,}")

    # Merge SOC code
    df = df.merge(cw, on="OCC", how="left")
    match_rate = df["occ_code"].notna().mean()
    print(f"OCC-to-SOC match rate: {match_rate:.1%}")
    df = df.dropna(subset=["occ_code"])

    # ----- Construct regression variables (Mincer) --------------------------
    df["log_wage"] = np.log(df["INCWAGE"])
    df["female"]   = (df["SEX"] == 2).astype(int)
    df["college"]  = (df["EDUCD"] >= 101).astype(int)
    df["age_sq"]   = df["AGE"] ** 2

    # Age groups for heterogeneity (paper Table 7)
    df["age_young"] = (df["AGE"] <= 34).astype(int)
    df["age_old"]   = (df["AGE"] >= 55).astype(int)

    # ----- Merge in AI demand measures (2020 baseline + lagged + rolling) ---
    panel = pd.read_parquet(DF_SOC_PANEL_PARQUET)

    # Time-invariant baseline (the main regressor used in paper sections 5.1-5.5)
    baseline = panel.drop_duplicates("occ_code")[
        ["occ_code", "cosine_v3_2020", "sent_max_2020", "ai_keyword_2020"]
    ]
    df = df.merge(baseline, on="occ_code", how="left")

    # Year-by-year lagged measure (Appendix D Table 12 timing robustness)
    panel_lagged = panel[
        ["occ_code", "year", "cosine_v3_lag1", "sent_max_lag1",
         "cosine_v3_3yr_rolling", "sent_max_3yr_rolling",
         "n_postings", "log_n_postings"]
    ].rename(columns={"year": "YEAR"})
    df = df.merge(panel_lagged, on=["occ_code", "YEAR"], how="left")

    # Standardized AI demand measures (per-SD scaling; paper section 4)
    # Winsorize at p99 first, following the paper's standard treatment.
    for col in ["cosine_v3_2020", "sent_max_2020",
                "cosine_v3_lag1",  "sent_max_lag1",
                "cosine_v3_3yr_rolling", "sent_max_3yr_rolling"]:
        df[f"{col}_std"] = standardize(winsorize(df[col]))

    # ----- Merge in O*NET task indices --------------------------------------
    onet_idx = pd.read_parquet(ONET_INDICES_PARQUET)
    df = df.merge(onet_idx, on="occ_code", how="left")

    # ----- Save -------------------------------------------------------------
    keep_cols = [
        # Regression keys
        "YEAR", "STATEFIP", "occ_code",
        # Outcomes
        "log_wage", "INCWAGE",
        # Weights
        "PERWT",
        # Mincer covariates
        "AGE", "age_sq", "female", "college",
        "age_young", "age_old",
        "EDUCD", "DEGFIELD",
        # AI demand: standardized (regressors)
        "cosine_v3_2020_std", "sent_max_2020_std",
        "cosine_v3_lag1_std", "sent_max_lag1_std",
        "cosine_v3_3yr_rolling_std", "sent_max_3yr_rolling_std",
        # AI demand: raw (for reference)
        "cosine_v3_2020", "sent_max_2020", "ai_keyword_2020",
        # Posting volume control
        "n_postings", "log_n_postings",
        # O*NET task indices
        "index_skill", "index_ability", "index_activity",
    ]
    df_reg = df[keep_cols].dropna(subset=["log_wage", "cosine_v3_2020_std"])

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_reg.to_parquet(DF_ACS_REG_PARQUET, index=False)
    print(f"\nFinal regression sample: {len(df_reg):,} individuals")
    print(f"Saved to: {DF_ACS_REG_PARQUET}")
    return df_reg

# ============================================================================
# Section 8. Identification diagnostics (paper section 4.1, Table 3)
# ============================================================================
# Three diagnostic specifications motivate the choice of a time-invariant
# 2020 baseline AI demand measure:
#   Row 1: Baseline-only AI (main spec)
#   Row 2: + occupation FE     -> coefficient collapses to ~0
#   Row 3: smoothed AI          -> indistinguishable from Row 1
# ============================================================================

def fit_wls_cluster(formula, data, cluster_var=CLUSTER_VAR, weight_var=WEIGHT_VAR):
    """Fit a weighted least squares regression with cluster-robust standard
    errors (paper section 4 baseline estimator).

    The IPUMS person weight is passed as `weights`, and standard errors are
    clustered at the six-digit SOC level."""
    d = data.dropna(subset=[weight_var, cluster_var])
    return smf.wls(
        formula=formula,
        data=d,
        weights=d[weight_var],
    ).fit(
        cov_type="cluster",
        cov_kwds={"groups": d[cluster_var]},
    )


def extract_coef(result, varname):
    """Return (coef, se, p) for a single variable from a fitted result."""
    if varname not in result.params.index:
        return np.nan, np.nan, np.nan
    coef = result.params[varname]
    se   = result.bse[varname]
    p    = result.pvalues[varname]
    return coef, se, p


def fmt_coef(coef, se, p):
    """Format coef as 'X.XXX***' and SE as '(X.XXX)' for table output."""
    if np.isnan(coef):
        return "—", "—"
    return f"{coef:.3f}{stars(p)}", f"({se:.3f})"


def run_identification_diagnostics():
    """Reproduce paper Table 3."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)
    print(f"Loaded {len(df):,} individuals")

    rows = []

    # ----- Row 1: Baseline-only AI (main spec, paper Table 4 col 3) ---------
    f_main = (
        "log_wage ~ cosine_v3_2020_std "
        "+ AGE + age_sq + female + college "
        "+ index_skill + index_ability + index_activity "
        "+ log_n_postings + C(YEAR)"
    )
    r1 = fit_wls_cluster(f_main, df)
    coef, se, p = extract_coef(r1, "cosine_v3_2020_std")
    rows.append({"specification": "Baseline-only AI (main spec)",
                 "beta": fmt_coef(coef, se, p)[0],
                 "se":   fmt_coef(coef, se, p)[1]})

    # ----- Row 2: + occupation FE -> coefficient collapses ------------------
    # Use the year-by-year lagged measure here, since the 2020 baseline is
    # absorbed by occupation FE (no within-occupation variation).
    f_occfe = (
        "log_wage ~ cosine_v3_lag1_std "
        "+ AGE + age_sq + female + college "
        "+ log_n_postings + C(YEAR) + C(occ_code)"
    )
    r2 = fit_wls_cluster(f_occfe, df)
    coef, se, p = extract_coef(r2, "cosine_v3_lag1_std")
    rows.append({"specification": "+ occupation FE",
                 "beta": fmt_coef(coef, se, p)[0],
                 "se":   fmt_coef(coef, se, p)[1]})

    # ----- Row 3: smoothed AI (3-year rolling mean) -------------------------
    f_smooth = f_main.replace("cosine_v3_2020_std", "cosine_v3_3yr_rolling_std")
    r3 = fit_wls_cluster(f_smooth, df)
    coef, se, p = extract_coef(r3, "cosine_v3_3yr_rolling_std")
    rows.append({"specification": "Smoothed AI (3-year rolling mean)",
                 "beta": fmt_coef(coef, se, p)[0],
                 "se":   fmt_coef(coef, se, p)[1]})

    table_3 = pd.DataFrame(rows)
    table_3.to_csv(TABLES_DIR / "table_03_identification_diagnostics.csv", index=False)
    print("Table 3 saved")
    print(table_3.to_string(index=False))


# ============================================================================
# Section 9. Main regressions (paper Tables 4-10)
# ============================================================================

# ----- 9a. Main wage premium (paper Table 4) --------------------------------

def run_main_wage_premium(measure="cosine_v3_2020_std", table_id="table_04"):
    """Reproduce paper Table 4: 4-column ladder of the cross-occupation AI
    wage premium.

    The same procedure with measure='sent_max_2020_std' produces Appendix G
    Table 15 (sent-max robustness)."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)
    print(f"Loaded {len(df):,} individuals")

    # Column 1: individual demographics + year FE
    f_col1 = f"log_wage ~ {measure} + AGE + age_sq + female + college + C(YEAR)"

    # Column 2: + log lagged posting count
    f_col2 = f_col1 + " + log_n_postings"

    # Column 3 (PREFERRED SPEC): + O*NET task indices
    f_col3 = f_col2 + " + index_skill + index_ability + index_activity"

    # Column 4: column 3 estimated on the sample excluding SOC major group 15
    df_no15 = df[df["occ_code"].str[:2] != "15"]
    print(f"Excluding SOC 15: {len(df_no15):,} individuals "
          f"({100*(1-len(df_no15)/len(df)):.1f}% dropped)")

    rows = []
    for label, formula, data in [
        ("(1) Indiv. controls",      f_col1, df),
        ("(2) + log postings",       f_col2, df),
        ("(3) + O*NET (main spec)",  f_col3, df),
        ("(4) Excl. SOC 15",         f_col3, df_no15),
    ]:
        r = fit_wls_cluster(formula, data)
        coef, se, p = extract_coef(r, measure)
        b, s = fmt_coef(coef, se, p)
        rows.append({"column": label,
                     "beta_per_SD": b,
                     "SE": s,
                     "n_obs": int(r.nobs)})

    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / f"{table_id}_main_premium.csv", index=False)
    print(f"{table_id} saved (measure = {measure})")
    print(table.to_string(index=False))
    return table


# ----- 9b. Heterogeneity (paper Tables 5-7) ---------------------------------

def run_heterogeneity(measure="cosine_v3_2020_std", table_suffix=""):
    """Reproduce paper Tables 5 (gender), 6 (education), 7 (age).

    Each table augments the main specification with an interaction between
    standardized AI demand and a worker-level demographic indicator."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)

    base_controls = (
        "AGE + age_sq + female + college "
        "+ index_skill + index_ability + index_activity "
        "+ log_n_postings + C(YEAR)"
    )

    # ----- Table 5: Gender (male is the omitted category) ------------------
    f_gender = f"log_wage ~ {measure} + {measure}:female + {base_controls}"
    r = fit_wls_cluster(f_gender, df)
    rows_5 = []
    for var, label in [(measure,           "AI demand (male, base)"),
                       (f"{measure}:female", "AI demand x Female")]:
        coef, se, p = extract_coef(r, var)
        b, s = fmt_coef(coef, se, p)
        rows_5.append({"term": label, "beta": b, "SE": s})
    table_5 = pd.DataFrame(rows_5)
    table_5.to_csv(TABLES_DIR / f"table_05_heterogeneity_gender{table_suffix}.csv", index=False)
    print("Table 5 (gender):")
    print(table_5.to_string(index=False))
    print()

    # ----- Table 6: Education (no-college is the omitted category) ---------
    f_edu = f"log_wage ~ {measure} + {measure}:college + {base_controls}"
    r = fit_wls_cluster(f_edu, df)
    rows_6 = []
    for var, label in [(measure,            "AI demand (no college, base)"),
                       (f"{measure}:college", "AI demand x College")]:
        coef, se, p = extract_coef(r, var)
        b, s = fmt_coef(coef, se, p)
        rows_6.append({"term": label, "beta": b, "SE": s})
    table_6 = pd.DataFrame(rows_6)
    table_6.to_csv(TABLES_DIR / f"table_06_heterogeneity_education{table_suffix}.csv", index=False)
    print("Table 6 (education):")
    print(table_6.to_string(index=False))
    print()

    # ----- Table 7: Age (prime age 35-54 is the omitted category) ----------
    f_age = (f"log_wage ~ {measure} "
             f"+ {measure}:age_young + {measure}:age_old "
             f"+ {base_controls}")
    r = fit_wls_cluster(f_age, df)
    rows_7 = []
    for var, label in [(measure,              "AI demand (prime 35-54, base)"),
                       (f"{measure}:age_young", "AI demand x Young (<=34)"),
                       (f"{measure}:age_old",   "AI demand x Old (>=55)")]:
        coef, se, p = extract_coef(r, var)
        b, s = fmt_coef(coef, se, p)
        rows_7.append({"term": label, "beta": b, "SE": s})
    table_7 = pd.DataFrame(rows_7)
    table_7.to_csv(TABLES_DIR / f"table_07_heterogeneity_age{table_suffix}.csv", index=False)
    print("Table 7 (age):")
    print(table_7.to_string(index=False))


# ----- 9c. Within-occupation wage dispersion (paper Table 8) ----------------

def run_dispersion(measure="cosine_v3_2020", table_id="table_08"):
    """Reproduce paper Table 8: regression of within-cell wage-distribution
    statistics on standardized AI demand at the (occupation, year) level.

    Five outcomes: 90-10 gap, 90-50 gap, 50-10 gap, 75-25 IQR, within-cell SD
    of log wages. Cells with fewer than 30 workers are dropped."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)

    # ----- Build cell-level dispersion outcomes -----------------------------
    def weighted_quantile(g, q):
        s = g["log_wage"].values
        w = g["PERWT"].values
        order = np.argsort(s)
        s, w = s[order], w[order]
        cum = np.cumsum(w) / w.sum()
        return np.interp(q, cum, s)

    def cell_stats(g):
        if len(g) < 30:
            return pd.Series({k: np.nan for k in
                              ["p10", "p25", "p50", "p75", "p90", "sd_logwage", "n"]})
        return pd.Series({
            "p10": weighted_quantile(g, 0.10),
            "p25": weighted_quantile(g, 0.25),
            "p50": weighted_quantile(g, 0.50),
            "p75": weighted_quantile(g, 0.75),
            "p90": weighted_quantile(g, 0.90),
            "sd_logwage": np.sqrt(np.cov(g["log_wage"], aweights=g["PERWT"])),
            "n": len(g),
        })

    print("Building cell-level dispersion outcomes...")
    cells = (df.groupby(["occ_code", "YEAR"])
               .apply(cell_stats)
               .reset_index()
               .dropna(subset=["p10"]))
    cells["gap_90_10"] = cells["p90"] - cells["p10"]
    cells["gap_90_50"] = cells["p90"] - cells["p50"]
    cells["gap_50_10"] = cells["p50"] - cells["p10"]
    cells["gap_75_25"] = cells["p75"] - cells["p25"]
    print(f"  -> {len(cells):,} (occupation, year) cells with >=30 workers")

    # Merge in standardized AI demand and cell-level controls
    panel = pd.read_parquet(DF_SOC_PANEL_PARQUET)
    onet_idx = pd.read_parquet(ONET_INDICES_PARQUET)

    cells = cells.merge(
        panel[["occ_code", "year", "cosine_v3_2020", "sent_max_2020", "log_n_postings"]]
             .rename(columns={"year": "YEAR"}),
        on=["occ_code", "YEAR"], how="left",
    )
    cells = cells.merge(onet_idx, on="occ_code", how="left")
    cells["ai_std"] = standardize(winsorize(cells[measure]))
    cells = cells.dropna(subset=["ai_std", "gap_90_10",
                                 "index_skill", "index_ability", "index_activity",
                                 "log_n_postings"])

    # ----- Run the dispersion regression for each outcome -------------------
    outcomes = [
        ("gap_90_10",  "90-10 gap (total)"),
        ("gap_90_50",  "90-50 gap (upper tail)"),
        ("gap_50_10",  "50-10 gap (lower tail)"),
        ("gap_75_25",  "75-25 gap (IQR)"),
        ("sd_logwage", "Standard deviation"),
    ]
    rows = []
    for col, label in outcomes:
        f = (f"{col} ~ ai_std + index_skill + index_ability + index_activity "
             f"+ log_n_postings + C(YEAR)")
        d = cells.dropna(subset=[col]).copy()
        # Weight cells by cell size, cluster on occupation
        r = smf.wls(formula=f, data=d, weights=d["n"]).fit(
            cov_type="cluster",
            cov_kwds={"groups": d["occ_code"]},
        )
        coef, se, p = extract_coef(r, "ai_std")
        b, s = fmt_coef(coef, se, p)
        rows.append({"outcome": label, "beta": b, "SE": s})

    table_8 = pd.DataFrame(rows)
    table_8.to_csv(TABLES_DIR / f"{table_id}_dispersion.csv", index=False)
    print(f"\n{table_id} saved")
    print(table_8.to_string(index=False))


# ----- 9d. Quantile regression (paper Table 9) ------------------------------

def run_quantile_regression(measure="cosine_v3_2020_std", table_id="table_09"):
    """Reproduce paper Table 9: AI premium estimated at each quantile of the
    conditional log-wage distribution (q10, q25, q50, q75, q90).

    Estimated on a fixed random subsample of 500,000 observations to keep
    estimation feasible at the scale of the merged panel (paper section 5.4)."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)
    rng = np.random.default_rng(RANDOM_SEED)
    if len(df) > QUANTILE_N:
        idx = rng.choice(len(df), size=QUANTILE_N, replace=False)
        df = df.iloc[idx].copy()
    print(f"Quantile regression sample: {len(df):,}")

    f = (f"log_wage ~ {measure} + AGE + age_sq + female + college "
         f"+ index_skill + index_ability + index_activity "
         f"+ log_n_postings + C(YEAR)")

    rows = []
    for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
        r = smf.quantreg(formula=f, data=df).fit(q=q, max_iter=2000)
        coef, se, p = extract_coef(r, measure)
        b, s = fmt_coef(coef, se, p)
        rows.append({"quantile": f"q{int(q*100)}", "beta": b, "SE": s})

    table_9 = pd.DataFrame(rows)

    # Compute q10/q90 ratio for the bottom row
    coef_q10 = smf.quantreg(formula=f, data=df).fit(q=0.10).params[measure]
    coef_q90 = smf.quantreg(formula=f, data=df).fit(q=0.90).params[measure]
    if coef_q90 > 0:
        ratio = coef_q10 / coef_q90
        table_9 = pd.concat([
            table_9,
            pd.DataFrame([{"quantile": "q10/q90", "beta": f"{ratio:.1f}x", "SE": ""}]),
        ], ignore_index=True)

    table_9.to_csv(TABLES_DIR / f"{table_id}_quantile.csv", index=False)
    print(f"\n{table_id} saved")
    print(table_9.to_string(index=False))


# ----- 9e. Alternative specifications (paper Table 10) ----------------------

def run_alternative_specs(measure="cosine_v3_2020_std", table_id="table_10"):
    """Reproduce paper Table 10: five alternative specifications probing the
    robustness of the main coefficient (paper section 5.5)."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)
    df_no15 = df[df["occ_code"].str[:2] != "15"]
    df_college = df[df["college"] == 1].copy()

    base_controls = (
        f"{measure} + AGE + age_sq + female + college "
        "+ index_skill + index_ability + index_activity "
        "+ log_n_postings + C(YEAR)"
    )

    rows = []
    specs = [
        ("Baseline (Specification 3)",
         f"log_wage ~ {base_controls}", df),
        ("+ State fixed effects",
         f"log_wage ~ {base_controls} + C(STATEFIP)", df),
        ("+ Detailed education FE (EDUCD)",
         f"log_wage ~ {base_controls.replace(' + college', '')} + C(EDUCD)", df),
        ("+ Field-of-degree FE (college sample, DEGFIELD)",
         f"log_wage ~ {base_controls.replace(' + college', '')} + C(DEGFIELD)",
         df_college),
        ("Excluding SOC major group 15 (Computer & Math)",
         f"log_wage ~ {base_controls}", df_no15),
    ]
    for label, formula, data in specs:
        r = fit_wls_cluster(formula, data)
        coef, se, p = extract_coef(r, measure)
        b, s = fmt_coef(coef, se, p)
        rows.append({"specification": label, "beta": b, "SE": s, "n_obs": int(r.nobs)})

    table_10 = pd.DataFrame(rows)
    table_10.to_csv(TABLES_DIR / f"{table_id}_alternative_specs.csv", index=False)
    print(f"{table_id} saved")
    print(table_10.to_string(index=False))

# ============================================================================
# Section 10. Appendix tables (paper Appendices D, E, F, G)
# ============================================================================

# ----- 10a. Timing robustness (paper Appendix D, Table 12) ------------------

def run_timing_robustness():
    """Reproduce paper Table 12: AI premium under three alternative timing
    constructions of the AI demand measure.

    The three estimates are within standard error of one another, motivating
    the choice of the time-invariant 2020 baseline as the main specification."""

    df = pd.read_parquet(DF_ACS_REG_PARQUET)

    base_controls = (
        "+ AGE + age_sq + female + college "
        "+ index_skill + index_ability + index_activity "
        "+ log_n_postings + C(YEAR)"
    )

    timings = [
        ("Year-by-year lagged AI[o,t-1]", "cosine_v3_lag1_std"),
        ("2020 baseline (main spec)",      "cosine_v3_2020_std"),
        ("Three-year rolling mean",        "cosine_v3_3yr_rolling_std"),
    ]

    rows = []
    for label, var in timings:
        f = f"log_wage ~ {var} {base_controls}"
        r = fit_wls_cluster(f, df)
        coef, se, p = extract_coef(r, var)
        b, s = fmt_coef(coef, se, p)
        rows.append({"timing": label, "beta_per_SD": b, "SE": s})

    table_12 = pd.DataFrame(rows)
    table_12.to_csv(TABLES_DIR / "table_12_timing_robustness.csv", index=False)
    print("Table 12 saved")
    print(table_12.to_string(index=False))


# ----- 10b. Variance decomposition (paper Appendix E, Table 13) -------------

def run_variance_decomposition():
    """Reproduce paper Table 13: decomposition of the (occupation, year) panel
    of the TF-IDF cosine AI demand measure into between-occupation and
    within-occupation variance components.

    Confirms that the dominant source of variation in AI demand is
    cross-occupational, supporting the time-invariant baseline specification."""

    panel = pd.read_parquet(DF_SOC_PANEL_PARQUET)
    panel = panel[panel["year"].between(2021, 2024)].dropna(subset=["cosine_v3"])

    overall_var = panel["cosine_v3"].var()

    # Between-occupation: variance of occupation-level means
    occ_means = panel.groupby("occ_code")["cosine_v3"].mean()
    var_between = occ_means.var()

    # Within-occupation: average across occupations of the year-to-year variance
    var_within = panel.groupby("occ_code")["cosine_v3"].var().mean()

    rows = [
        {"component": "Between occupations Var_B(AI)",
         "share_of_total": f"{100*var_between/overall_var:.1f}%"},
        {"component": "Within occupations across years Var_W(AI)",
         "share_of_total": f"{100*var_within /overall_var:.1f}%"},
    ]
    table_13 = pd.DataFrame(rows)
    table_13.to_csv(TABLES_DIR / "table_13_variance_decomposition.csv", index=False)
    print("Table 13 saved")
    print(table_13.to_string(index=False))


# ----- 10c. SOC2 means (paper Appendix F, Table 14) -------------------------

def run_soc2_means():
    """Reproduce paper Table 14: mean AI demand by two-digit SOC major group,
    computed across 2020-2025 at the posting level."""

    df = pd.read_parquet(DF_SENT_MAX_PARQUET)

    # SOC major group titles
    soc2_titles = {
        "11": "Management",
        "13": "Business & Financial Ops",
        "15": "Computer & Mathematical",
        "17": "Architecture & Engineering",
        "19": "Life, Physical, Social Sci",
        "21": "Community Service",
        "23": "Legal",
        "25": "Education",
        "27": "Arts & Media",
        "29": "Healthcare Practitioners",
        "31": "Healthcare Support",
        "33": "Protective Service",
        "35": "Food Preparation",
        "37": "Building & Grounds",
        "39": "Personal Care",
        "41": "Sales",
        "43": "Office & Admin Support",
        "45": "Farming, Fishing, Forestry",
        "47": "Construction",
        "49": "Installation & Repair",
        "51": "Production",
        "53": "Transportation",
    }

    out = (df.groupby("soc2")
             .agg(cosine_v3=("cosine_v3",  "mean"),
                  sent_max=("sent_max",    "mean"),
                  keyword=("ai_keyword",   "mean"),
                  n_postings=("job_hash",  "count"))
             .reset_index())
    out["soc2_title"] = out["soc2"].map(soc2_titles)
    out = out.dropna(subset=["soc2_title"]).sort_values("cosine_v3", ascending=False)

    # Format as percent for readability
    for col in ["cosine_v3", "sent_max", "keyword"]:
        out[col] = (100 * out[col]).round(2).astype(str) + "%"

    out = out[["soc2", "soc2_title", "cosine_v3", "sent_max", "keyword", "n_postings"]]
    out.to_csv(TABLES_DIR / "table_14_soc2_means.csv", index=False)
    print(f"Table 14 saved ({len(out)} SOC major groups)")


# ----- 10d. Sent-max robustness (paper Appendix G, Tables 15-20) ------------

def run_sent_max_robustness():
    """Reproduce paper Tables 15-20: replicate the main analysis using the
    sentence-level maximum cosine measure in place of the TF-IDF cosine.

    Each function from Section 9 is re-run with measure='sent_max_2020_std'
    and the corresponding sent-max-aggregated cell-level outcome."""

    print(">>> Table 15: Main wage premium (sent-max)")
    run_main_wage_premium(measure="sent_max_2020_std", table_id="table_15")

    print("\n>>> Tables 16-18: Heterogeneity (sent-max)")
    run_heterogeneity(measure="sent_max_2020_std", table_suffix="_sent_max")
    # Rename outputs to match Appendix G table numbers
    for src, dst in [
        ("table_05_heterogeneity_gender_sent_max.csv",    "table_16_heterogeneity_gender_sent_max.csv"),
        ("table_06_heterogeneity_education_sent_max.csv", "table_17_heterogeneity_education_sent_max.csv"),
        ("table_07_heterogeneity_age_sent_max.csv",       "table_18_heterogeneity_age_sent_max.csv"),
    ]:
        src_path = TABLES_DIR / src
        if src_path.exists():
            src_path.rename(TABLES_DIR / dst)

    print("\n>>> Table 19: Within-occupation dispersion (sent-max)")
    run_dispersion(measure="sent_max_2020", table_id="table_19")

    print("\n>>> Table 20: Quantile regression (sent-max)")
    run_quantile_regression(measure="sent_max_2020_std", table_id="table_20")


# ============================================================================
# Main entry point
# ============================================================================
# Run the full pipeline end-to-end. Each step writes its output to disk so
# downstream steps can be re-run independently. To rerun a single section,
# call the corresponding function directly from a Python session.
# ============================================================================

def main():
    """Run the full pipeline: postings -> measures -> panel -> regressions."""

    # ----- Part I. Build the data --------------------------------------------
    print("=" * 76)
    print("Part I. Build the data")
    print("=" * 76)
    join_postings_descriptions()           # Section 2
    join_onet_taxonomy()                   # Section 3
    build_keyword_rate()                   # Section 4a
    build_tfidf_cosine_v3()                # Section 4b
    build_sent_max_cosine()                # Section 4c
    validate_measures()                    # Section 5  -> Tables 1, 2
    build_soc_year_panel()                 # Section 6
    build_onet_task_indices()              # Section 7 (helper)
    build_acs_regression_sample()          # Section 7

    # ----- Part II. Run the regressions --------------------------------------
    print("\n" + "=" * 76)
    print("Part II. Run the regressions")
    print("=" * 76)
    run_identification_diagnostics()       # Section 8  -> Table 3
    run_main_wage_premium()                # Section 9a -> Table 4
    run_heterogeneity()                    # Section 9b -> Tables 5-7
    run_dispersion()                       # Section 9c -> Table 8
    run_quantile_regression()              # Section 9d -> Table 9
    run_alternative_specs()                # Section 9e -> Table 10

    # ----- Part III. Appendix tables -----------------------------------------
    print("\n" + "=" * 76)
    print("Part III. Appendix tables")
    print("=" * 76)
    run_timing_robustness()                # Section 10a -> Table 12
    run_variance_decomposition()           # Section 10b -> Table 13
    run_soc2_means()                       # Section 10c -> Table 14
    run_sent_max_robustness()              # Section 10d -> Tables 15-20

    print("\n" + "=" * 76)
    print(f"Pipeline complete. Tables written to: {TABLES_DIR}")
    print("=" * 76)


if __name__ == "__main__":
    main()


# ============================================================================
# Section 11. Figures (paper Appendix C)
# ============================================================================
# Two figures from paper Appendix C:
#   Figure 1: TF-IDF cosine and sentence-level max cosine, normalized monthly
#             trend by SOC major group (22-panel grid), 2020-2025.
#   Figure 2: Monthly trend of three AI demand measures (keyword, TF-IDF
#             cosine, sentence-level max) across the full corpus, 2020-2025.
# ============================================================================

import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# ----- 11a. Figure 1: 22-panel SOC trend ------------------------------------

def make_figure_1():
    """Reproduce paper Figure 1: monthly trend of TF-IDF cosine v3 and
    sentence-level max cosine, normalized to a 2020H1 = 100 base, plotted
    in a 22-panel grid by SOC major group (paper Appendix C)."""

    df = pd.read_parquet(DF_SENT_MAX_PARQUET)
    print(f"Loaded {len(df):,} postings")

    df["posting_date"] = pd.to_datetime(df["posting_date"])
    df["year_month"] = df["posting_date"].dt.to_period("M")

    # Compute monthly mean of each measure within each SOC major group
    monthly = (
        df.groupby(["soc2", "year_month"])
          .agg(cosine_v3=("cosine_v3", "mean"),
               sent_max=("sent_max",   "mean"))
          .reset_index()
    )
    monthly["date"] = monthly["year_month"].dt.to_timestamp()

    # Normalize each SOC group to 2020H1 base = 100
    base_period = monthly[monthly["date"].dt.year == 2020]
    base = (base_period[base_period["date"].dt.month <= 6]
            .groupby("soc2")[["cosine_v3", "sent_max"]].mean()
            .add_suffix("_base").reset_index())
    monthly = monthly.merge(base, on="soc2", how="left")
    monthly["cosine_v3_idx"] = 100 * monthly["cosine_v3"] / monthly["cosine_v3_base"]
    monthly["sent_max_idx"]  = 100 * monthly["sent_max"]  / monthly["sent_max_base"]

    # SOC major group titles
    soc2_titles = {
        "11": "Management",            "13": "Business & Fin.",
        "15": "Computer & Math",       "17": "Arch. & Eng.",
        "19": "Life/Phys/Soc Sci",     "21": "Community Svc.",
        "23": "Legal",                 "25": "Education",
        "27": "Arts & Media",          "29": "Healthcare Pract.",
        "31": "Healthcare Supp.",      "33": "Protective Svc.",
        "35": "Food Prep.",            "37": "Bldg. & Grounds",
        "39": "Personal Care",         "41": "Sales",
        "43": "Office & Admin",        "45": "Farming",
        "47": "Construction",          "49": "Install & Repair",
        "51": "Production",            "53": "Transportation",
    }
    soc2_order = list(soc2_titles.keys())

    # 22-panel grid (6 rows x 4 cols)
    fig, axes = plt.subplots(6, 4, figsize=(16, 18), sharex=True)
    axes = axes.flatten()

    for i, soc in enumerate(soc2_order):
        ax = axes[i]
        d = monthly[monthly["soc2"] == soc].sort_values("date")
        if len(d) == 0:
            ax.axis("off")
            continue
        ax.plot(d["date"], d["cosine_v3_idx"], color="darkorange",
                linewidth=1.0, label="Cosine v3")
        ax.plot(d["date"], d["sent_max_idx"], color="purple",
                linewidth=1.0, label="Sent Max", alpha=0.7)
        ax.axvline(pd.Timestamp("2022-11-30"), color="gray",
                   linestyle="--", linewidth=0.8)   # ChatGPT release
        ax.set_title(f"{soc} {soc2_titles[soc]}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=7)

    # Hide any unused panels in the 6x4 grid
    for j in range(len(soc2_order), len(axes)):
        axes[j].axis("off")

    fig.suptitle("Cosine v3 vs Sent Max: Normalized Monthly Trend by SOC",
                 fontsize=12, y=0.995)
    plt.tight_layout()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "figure_01_soc_trend.pdf"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 1 saved to: {out}")


# ----- 11b. Figure 2: three-measure overlay ---------------------------------

def make_figure_2():
    """Reproduce paper Figure 2: monthly trend of three AI demand measures
    (keyword, TF-IDF cosine v3, sentence-level max) across the full corpus
    (paper Appendix C). All three are reported in percentage points."""

    df = pd.read_parquet(DF_SENT_MAX_PARQUET)
    df["posting_date"] = pd.to_datetime(df["posting_date"])
    df["year_month"] = df["posting_date"].dt.to_period("M")

    monthly = (
        df.groupby("year_month")
          .agg(keyword=("ai_keyword", "mean"),
               cosine_v3=("cosine_v3", "mean"),
               sent_max=("sent_max", "mean"))
          .reset_index()
    )
    monthly["date"] = monthly["year_month"].dt.to_timestamp()

    # Convert to percentage points
    for col in ["keyword", "cosine_v3", "sent_max"]:
        monthly[col] = 100 * monthly[col]

    # Coefficients of variation (reported in paper Figure 2 footnote)
    cv = lambda s: s.std() / s.mean()
    cv_kw, cv_cs, cv_sm = cv(monthly["keyword"]), cv(monthly["cosine_v3"]), cv(monthly["sent_max"])

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(monthly["date"], monthly["keyword"],   linestyle=":",  color="black",
            linewidth=1.2, label="Keyword Rate (monthly)")
    ax.plot(monthly["date"], monthly["cosine_v3"], linestyle="-",  color="black",
            linewidth=1.5, label="TF-IDF Cosine v3 (monthly)")
    ax.plot(monthly["date"], monthly["sent_max"],  linestyle="--", color="black",
            linewidth=1.2, label="Sentence Max (monthly)")
    ax.axvline(pd.Timestamp("2022-11-30"), color="gray", linestyle="--", linewidth=0.8)
    ax.text(pd.Timestamp("2022-11-30"), ax.get_ylim()[1]*0.95, " ChatGPT",
            fontsize=8, color="gray", verticalalignment="top")

    ax.set_xlabel("")
    ax.set_ylabel("AI Measure (%)")
    ax.set_title("Monthly Trend of Three AI Demand Measures, 2020-2025", fontsize=11)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    # CV annotation box
    cv_text = (f"Keyword CV   = {cv_kw:.2f}\n"
               f"Cosine v3 CV = {cv_cs:.2f}\n"
               f"Sent Max CV  = {cv_sm:.2f}")
    ax.text(0.02, 0.98, cv_text, transform=ax.transAxes,
            fontsize=8, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.8))

    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / "figure_02_three_measures.pdf"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure 2 saved to: {out}")