# -------------------------------------------------------------------
# FULL COURSEWORK — TOXIC COMMENT ANALYSIS
# Student ID: up2158902
# Combination of parts 1, 2, 3, 4, 5, and 6.
# -------------------------------------------------------------------

# -------------------------------------------------
# COLLECTED IMPORTS
# -------------------------------------------------
import os
import re
import pandas as pd
import numpy as np
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl
import networkx as nx
import math

from io import StringIO
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
from gensim.models import Word2Vec

# Try to import sentence-transformers for BERT (Part 5)
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print("Warning: sentence-transformers not installed. BERT steps will be skipped.")

# Configure Seaborn style
sns.set(style="whitegrid", palette="muted")
pd.options.mode.chained_assignment = None  # Suppress SettingWithCopyWarning

# -------------------------------------------------
# SETUP OUTPUT FOLDERS AND SHARED VARIABLES
# -------------------------------------------------
output_dir_part1 = "output_part1"
output_dir_part2 = "output_part2"
output_dir_part3 = "output_part3"
output_dir_part4 = "output_part4"
output_dir_part5 = "output_part5"
output_dir_part6 = "output_part6"

os.makedirs(output_dir_part1, exist_ok=True)
os.makedirs(output_dir_part2, exist_ok=True)
os.makedirs(output_dir_part3, exist_ok=True)
os.makedirs(output_dir_part4, exist_ok=True)
os.makedirs(output_dir_part5, exist_ok=True)
os.makedirs(output_dir_part6, exist_ok=True)

# Shared label columns
label_cols = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']

# -------------------------------------------------
# PART 1 — DATA LOADING & EXPLORATION
# -------------------------------------------------
print("--- STARTING PART 1: DATA LOADING & EXPLORATION ---")

# Step 1: Load the dataset
df = pd.read_csv("train.csv")
print("Preview of dataset:")
print(df.head())

# Step 2: Check dataset structure and types
print("\n--- Dataset Info ---")
buffer = StringIO()
df.info(buf=buffer)
info_str = buffer.getvalue()
print(info_str)

print("\n--- Statistical Summary ---")
desc = df.describe()
print(desc)

# SAVE exploration outputs
desc.to_csv(os.path.join(output_dir_part1, "part1_basic_statistics.csv"))
with open(os.path.join(output_dir_part1, "part1_dataset_info.txt"), "w") as f:
    f.write(info_str)

# Step 3: Check for missing values and duplicates
print("\n--- Missing Values per Column ---")
missing_series = df.isnull().sum()
print(missing_series)

# save missing values
missing_df = missing_series.to_frame(name="missing_count")
missing_df.to_csv(os.path.join(output_dir_part1, "part1_missing_values.csv"))

duplicates = df.duplicated().sum()
print(f"\nNumber of duplicate rows: {duplicates}")

# save duplicates info
with open(os.path.join(output_dir_part1, "part1_duplicates_info.txt"), "w") as f:
    f.write(f"Number of duplicate rows: {duplicates}\n")

total_missing = int(df.isnull().sum().sum())
missing_msg = (
    "No missing values were found."
    if total_missing == 0
    else f"Total missing values in dataset: {total_missing}"
)

# Step 4: Explore label balance
df[label_cols] = df[label_cols].fillna(0).astype(int).clip(0, 1) # Clean labels early

label_counts = df[label_cols].sum().sort_values(ascending=False)
total_comments = len(df)
label_percentages = (label_counts / total_comments) * 100

label_summary = pd.DataFrame({
    "Count": label_counts,
    "Percentage": label_percentages.round(2)
}).sort_values(by="Count", ascending=False)

label_summary_display = label_summary.copy()
label_summary_display["Percentage"] = label_summary_display["Percentage"].astype(str) + "%"

print("\n--- Distribution of Toxicity Labels (Count & %) ---")
print(label_summary_display)

# Step 5: Visualisation - Label Distribution
plt.figure(figsize=(9, 6))
ax = sns.barplot(
    x=label_summary.index,
    y=label_summary["Count"]
)
plt.title("Distribution of Toxicity Labels")
plt.xlabel("Label Type")
plt.ylabel("Number of Comments")

for i, val in enumerate(label_summary["Count"]):
    pct = label_summary["Percentage"].iloc[i]
    ax.text(i, val + max(1, val * 0.01), f"{pct:.2f}%", ha='center', va='bottom', fontsize=9)

plt.xticks(rotation=45)
plt.tight_layout()
plot_path = os.path.join(output_dir_part1, "part1_label_distribution.png")
plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.close() # Close plot immediately
print(f"\nFigure saved to: {plot_path}")

# Toxic vs Non-Toxic Bar Chart
non_toxic = (df[label_cols].sum(axis=1) == 0).sum()
toxic = len(df) - non_toxic

toxicity_counts = pd.Series({"Non-Toxic": non_toxic, "Toxic": toxic})

plt.figure(figsize=(5, 4))
ax2 = sns.barplot(x=toxicity_counts.index, y=toxicity_counts.values, color="steelblue")
plt.title("Toxic vs Non-Toxic Comments")
plt.xlabel("Category")
plt.ylabel("Number of Comments")

for i, val in enumerate(toxicity_counts.values):
    pct = (val / len(df)) * 100
    ax2.text(i, val + max(1, val * 0.01), f"{pct:.2f}%", ha='center', va='bottom', fontsize=10)

plt.tight_layout()
tox_plot_path = os.path.join(output_dir_part1, "part1_toxic_vs_nontoxic.png")
plt.savefig(tox_plot_path, dpi=300, bbox_inches="tight")
plt.close() # Close plot immediately
print(f"Toxic vs Non-Toxic figure saved to: {tox_plot_path}")

# Step 6: Save summary table
table_path = os.path.join(output_dir_part1, "part1_label_summary.csv")
label_summary_display.to_csv(table_path)
print(f"Label summary saved to: {table_path}")

# Step 7: Basic insights summary
if duplicates == 0:
    dup_sentence = "No duplicate entries were found."
else:
    dup_sentence = f"{duplicates} duplicate rows were identified (retained as the brief requires identification, not removal)."

summary = f"""
The dataset contains {total_comments:,} comments collected from Wikipedia.
Among them, {toxic:,} comments ({toxic/total_comments*100:.2f}%) show at least one form of toxicity,
while {non_toxic:,} comments are clean.
The most common toxic type is '{label_summary.index[0]}' ({label_summary['Percentage'].iloc[0]:.2f}%),
followed by '{label_summary.index[1]}' ({label_summary['Percentage'].iloc[1]:.2f}%).
{missing_msg} {dup_sentence}
"""
with open(os.path.join(output_dir_part1, "part1_summary_overview.txt"), "w") as f:
    f.write(summary)
print(f"\n--- PART 1 COMPLETE ---\n")


# -------------------------------------------------------------------
# PART 2 — TEXT PREPROCESSING AND NORMALIZATION
# (Uses df from Part 1)
# -------------------------------------------------------------------
print("--- STARTING PART 2: TEXT PREPROCESSING AND NORMALIZATION ---")

# Step 1: Ensure NLTK resources are available
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")
try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4")

# NEW (important for Windows + new NLTK versions)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab")


# Step 2: Load dataset (already loaded in Part 1)
print("Dataset loaded for preprocessing (from Part 1).")

# Some rows may have NaN in comment_text — fill with empty string
df["comment_text"] = df["comment_text"].fillna("")

# Step 3: Define cleaning / normalization function
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_and_tokenize(text: str):
    """
    1. lowercase
    2. remove punctuation, numbers, extra spaces
    3. tokenize
    4. remove stopwords
    5. lemmatize
    returns: (cleaned_text_str, tokens_list)
    """
    # 1. lowercase
    text = text.lower()

    # 2. remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    # 3. tokenize
    tokens = word_tokenize(text)

    # 4. remove stopwords
    tokens = [t for t in tokens if t not in stop_words]

    # 5. lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    # join back to string for saving
    cleaned_text = " ".join(tokens)

    return cleaned_text, tokens

# Step 4: Apply preprocessing to all comments
cleaned_texts = []
token_lists = []

print("Preprocessing comments...")
for text in df["comment_text"]:
    cleaned, tokens = clean_and_tokenize(text)
    cleaned_texts.append(cleaned)
    token_lists.append(tokens)

df["cleaned_text"] = cleaned_texts
df["tokens"] = df["cleaned_text"].apply(lambda x: x.split())

print("Preprocessing completed.")

# Step 5: Inspect sample comments (before vs after)
sample_preview = df[["comment_text", "cleaned_text"]].head(20)
sample_path = os.path.join(output_dir_part2, "part2_sample_preview.csv")
sample_preview.to_csv(sample_path, index=False)
print(f"Sample cleaned comments saved to: {sample_path}")

# Step 6: Save the full cleaned dataset
cleaned_path = os.path.join(output_dir_part2, "part2_cleaned_data.csv")
df.to_csv(cleaned_path, index=False)
print(f"Full cleaned dataset saved to: {cleaned_path}")

# Step 7: Extra small report
with open(os.path.join(output_dir_part2, "part2_summary.txt"), "w") as f:
    f.write("Part 2 — Text Preprocessing and Normalization\n")
    f.write(f"Total rows processed: {len(df)}\n")
    f.write("Steps applied: lowercase, punctuation/number removal, stopword removal, lemmatization, tokenization.\n")
    f.write("Output columns added: cleaned_text, tokens\n")
print(f"\n--- PART 2 COMPLETE ---\n")


# -------------------------------------------------------------------
# PART 3 — BIGRAM EXTRACTION AND RANKING
# -------------------------------------------------------------------
print("--- STARTING PART 3: BIGRAM EXTRACTION AND RANKING ---")

# label columns from coursework
# label_cols defined in Part 1 setup
df["is_toxic"] = df[label_cols].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)

# Helper function
def get_top_ngrams(text_series, ngram_range=(2, 2), top_n=50, use_tfidf=False, min_doc_freq=2):
    text_series = text_series.fillna("").astype(str)

    if use_tfidf:
        vectorizer = TfidfVectorizer(ngram_range=ngram_range, min_df=min_doc_freq)
    else:
        vectorizer = CountVectorizer(ngram_range=ngram_range, min_df=min_doc_freq)

    matrix = vectorizer.fit_transform(text_series)
    vocab = vectorizer.get_feature_names_out()

    if use_tfidf:
        scores = matrix.mean(axis=0).A1
    else:
        scores = matrix.sum(axis=0).A1

    df_scores = pd.DataFrame({
        "bigram": vocab,
        "score": scores
    }).sort_values(by="score", ascending=False)

    return df_scores.head(top_n), df_scores

# Step 2 — Split toxic vs non-toxic
toxic_texts = df[df["is_toxic"] == 1]["cleaned_text"]
nontoxic_texts = df[df["is_toxic"] == 0]["cleaned_text"]

print(f"Total toxic comments: {len(toxic_texts)}")
print(f"Total non-toxic comments: {len(nontoxic_texts)}")

# --- Compute Bigrams (Frequency) ---
# top 50 + full dataframes
top50_toxic_freq, full_toxic_freq = get_top_ngrams(toxic_texts, use_tfidf=False, top_n=100000)
top50_nontoxic_freq, full_nontoxic_freq = get_top_ngrams(nontoxic_texts, use_tfidf=False, top_n=100000)

# --- Compute Bigrams (TF-IDF) ---
top50_toxic_tfidf, full_toxic_tfidf = get_top_ngrams(toxic_texts, use_tfidf=True, top_n=100000)
top50_nontoxic_tfidf, full_nontoxic_tfidf = get_top_ngrams(nontoxic_texts, use_tfidf=True, top_n=100000)

# --- Filters for toxic side ---
DOMAIN_STOP = {
    "wikipedia", "wiki", "user", "page", "edit", "http", "https",
    "org", "com", "talk", "unsigned", "comment", "ip", "address"
}
TOXIC_WORDS = {
    "fuck", "fucking", "shit", "bitch", "asshole", "cunt", "dick",
    "faggot", "moron", "idiot", "pussy", "nigger", "bastard", "gay"
}
def is_domain_bigram(bigram: str) -> bool:
    tokens = bigram.split()
    return any(t in DOMAIN_STOP for t in tokens)
def contains_toxic_word(bigram: str) -> bool:
    tokens = bigram.split()
    return any(t in TOXIC_WORDS for t in tokens)

# Apply filters and save for Part 4
toxic_freq_filtered = full_toxic_freq[
    ~full_toxic_freq["bigram"].apply(is_domain_bigram) &
    full_toxic_freq["bigram"].apply(contains_toxic_word)
].head(1000) # Save top 1000 filtered bigrams
toxic_tfidf_filtered = full_toxic_tfidf[
    ~full_toxic_tfidf["bigram"].apply(is_domain_bigram) &
    full_toxic_tfidf["bigram"].apply(contains_toxic_word)
].head(1000)

toxic_freq_filtered_path = os.path.join(output_dir_part3, "part3_toxic_bigrams_frequency.csv")
toxic_freq_filtered.to_csv(toxic_freq_filtered_path, index=False)
toxic_tfidf_filtered.to_csv(os.path.join(output_dir_part3, "part3_toxic_bigrams_tfidf.csv"), index=False)
full_nontoxic_freq.to_csv(os.path.join(output_dir_part3, "part3_nontoxic_bigrams_frequency.csv"), index=False)
full_nontoxic_tfidf.to_csv(os.path.join(output_dir_part3, "part3_nontoxic_bigrams_tfidf.csv"), index=False)
print(f"Filtered toxic bigrams saved to: {toxic_freq_filtered_path}")

# Step 5 — Visualisations (using original top 50, not the filtered top 1000)
def plot_bigrams(df_bigrams, title, save_path):
    plt.figure(figsize=(10, 8))
    plot_df = df_bigrams.iloc[:50].iloc[::-1]
    sns.barplot(x="score", y="bigram", data=plot_df)
    plt.title(title, fontsize=14)
    plt.xlabel("Score")
    plt.ylabel("Bigram")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

plot_bigrams(
    toxic_freq_filtered.head(50), # Use filtered data for plotting toxic
    "Top 50 Toxic Bigrams (Frequency, filtered)",
    os.path.join(output_dir_part3, "part3_toxic_bigrams_top50_frequency.png")
)
plot_bigrams(
    toxic_tfidf_filtered.head(50),
    "Top 50 Toxic Bigrams (TF-IDF, filtered)",
    os.path.join(output_dir_part3, "part3_toxic_bigrams_top50_tfidf.png")
)
plot_bigrams(
    top50_nontoxic_freq,
    "Top 50 Non-Toxic Bigrams (Frequency)",
    os.path.join(output_dir_part3, "part3_nontoxic_bigrams_top50_frequency.png")
)
plot_bigrams(
    top50_nontoxic_tfidf,
    "Top 50 Non-Toxic Bigrams (TF-IDF)",
    os.path.join(output_dir_part3, "part3_nontoxic_bigrams_top50_tfidf.png")
)

# Step 6 — Summary
with open(os.path.join(output_dir_part3, "part3_summary.txt"), "w") as f:
    f.write("Part 3 — Bigram Extraction and Ranking\n")
    f.write(f"Toxic comments: {len(toxic_texts)}\n")
    f.write(f"Non-toxic comments: {len(nontoxic_texts)}\n")
    f.write("Saved files: ...\n")

print(f"\n--- PART 3 COMPLETE ---\n")


# -------------------------------------------------------------------
# PART 4 — GRAPH-BASED FEATURE ANALYSIS
# (Uses toxic bigrams from Part 3)
# -------------------------------------------------------------------
print("--- STARTING PART 4: GRAPH-BASED FEATURE ANALYSIS ---")

# -------------------------------------------------
# Step 0 — Setup I/O
# -------------------------------------------------
input_dir_part3 = "output_part3"
output_dir_part4 = "output_part4"
os.makedirs(output_dir_part4, exist_ok=True)

toxic_bigrams_path = os.path.join(input_dir_part3, "part3_toxic_bigrams_frequency.csv")
if not os.path.exists(toxic_bigrams_path):
    raise FileNotFoundError(
        "Could not find 'part3_toxic_bigrams_frequency.csv'. Run Part 3 before Part 4."
    )

# -------------------------------------------------
# Step 1 — Load bigrams
# -------------------------------------------------
bigrams_df = pd.read_csv(toxic_bigrams_path)

# keep only the top N to avoid an unreadable graph
TOP_N = 200
bigrams_df = bigrams_df.head(TOP_N)
print(f"✅ Loaded {len(bigrams_df)} toxic bigrams for graph building.")

# -------------------------------------------------
# Step 2 — Build co-occurrence graph
# -------------------------------------------------
G = nx.Graph()

for _, row in bigrams_df.iterrows():
    bigram = row["bigram"]
    score = row["score"]

    try:
        w1, w2 = bigram.split()
    except ValueError:
        continue  # skip malformed rows

    if w1 not in G:
        G.add_node(w1)
    if w2 not in G:
        G.add_node(w2)

    if G.has_edge(w1, w2):
        G[w1][w2]["weight"] += score
    else:
        G.add_edge(w1, w2, weight=score)

print(f"✅ Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

# -------------------------------------------------
# Step 3 — Centrality
# -------------------------------------------------
degree_centrality = nx.degree_centrality(G)
betweenness_centrality = nx.betweenness_centrality(G, normalized=True)

try:
    eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=200)
except nx.NetworkXError:
    eigenvector_centrality = {node: 0.0 for node in G.nodes()}

centrality_df = pd.DataFrame({
    "word": list(G.nodes()),
    "degree_centrality": [degree_centrality[n] for n in G.nodes()],
    "betweenness_centrality": [betweenness_centrality[n] for n in G.nodes()],
    "eigenvector_centrality": [eigenvector_centrality[n] for n in G.nodes()],
}).sort_values(by="eigenvector_centrality", ascending=False)

centrality_path = os.path.join(output_dir_part4, "part4_word_centrality.csv")
centrality_df.to_csv(centrality_path, index=False)
print(f"📄 Centrality scores saved to: {centrality_path}")

# -------------------------------------------------
# Step 4 — Visualise (recurring words = different colour)
# -------------------------------------------------
TOP_VIS = 20
top_nodes = centrality_df.head(TOP_VIS)["word"].tolist()
subG = G.subgraph(top_nodes).copy()

plt.figure(figsize=(12, 9), dpi=220)
plt.style.use("seaborn-v0_8-white")

pos = nx.spring_layout(subG, k=3.0, iterations=300, seed=42)

# light de-overlap
min_dist_all = 0.14
for _ in range(2):
    nodes_list = list(pos.keys())
    for i in range(len(nodes_list)):
        for j in range(i + 1, len(nodes_list)):
            n1, n2 = nodes_list[i], nodes_list[j]
            x1, y1 = pos[n1]
            x2, y2 = pos[n2]
            dx, dy = x2 - x1, y2 - y1
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < min_dist_all:
                shift = (min_dist_all - dist) / 2
                angle = math.atan2(dy, dx) if dist != 0 else 0
                pos[n2] = (x2 + math.cos(angle) * shift,
                           y2 + math.sin(angle) * shift)

# extra spacing for non-edges
min_dist_non_edge = 0.22
nodes_list = list(pos.keys())
for i in range(len(nodes_list)):
    for j in range(i + 1, len(nodes_list)):
        n1, n2 = nodes_list[i], nodes_list[j]
        if not subG.has_edge(n1, n2):
            x1, y1 = pos[n1]
            x2, y2 = pos[n2]
            dx, dy = x2 - x1, y2 - y1
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < min_dist_non_edge:
                shift = (min_dist_non_edge - dist) / 2
                angle = math.atan2(dy, dx) if dist != 0 else 0
                pos[n2] = (x2 + math.cos(angle) * shift,
                           y2 + math.sin(angle) * shift)

# colour base: eigenvector centrality
eig_vals = {n: eigenvector_centrality.get(n, 0.0) for n in subG.nodes()}
max_eig = max(eig_vals.values()) if eig_vals else 1.0
min_eig = min(eig_vals.values()) if eig_vals else 0.0
cmap = mpl.cm.Blues

# recurring words = nodes that appear in ≥2 bigrams in this subgraph
recurring_nodes = {n for n, deg in subG.degree() if deg >= 2}

# prepare node colours: blue normally, orange if recurring
node_colors = []
for n in subG.nodes():
    if n in recurring_nodes:
        node_colors.append("#f4a261")  # orange-ish for "repeats"
    else:
        # blue scale by eigenvector
        node_colors.append(
            cmap(0.25 + 0.75 * (eig_vals[n] - min_eig) / (max_eig - min_eig + 1e-6))
        )

node_sizes = [1900 * (eig_vals[n] / max_eig + 0.2) for n in subG.nodes()]

# draw edges (pale)
edges_normal = []
for u, v, d in subG.edges(data=True):
    if u != v:
        edges_normal.append((u, v, d.get("weight", 1.0)))
edges_normal = sorted(edges_normal, key=lambda x: x[2], reverse=True)[:60]
for (u, v, w) in edges_normal:
    nx.draw_networkx_edges(
        subG,
        pos,
        edgelist=[(u, v)],
        width=0.4 + min(2.0, w * 0.12),
        edge_color="lightgrey",
        alpha=0.4
    )

# draw nodes & labels
nx.draw_networkx_nodes(
    subG,
    pos,
    node_color=node_colors,
    node_size=node_sizes,
    edgecolors="white",
    linewidths=1.0,
    alpha=0.95
)
nx.draw_networkx_labels(
    subG,
    pos,
    font_size=9.3,
    font_weight="semibold",
    font_color="black"
)

plt.title(
    "Top 20 Influential Words (Toxic Bigram Co-occurrence Graph)",
    fontsize=12.5,
    pad=14
)
plt.axis("off")

plt.figtext(
    0.5, -0.05,
    "This graph shows the top 20 most influential words in toxic comments. "
    "Node size indicate influence (eigenvector centrality). ",
    wrap=True, ha="center", fontsize=10, color="dimgray"
)

plt.tight_layout()

final_clean_path = os.path.join(output_dir_part4, "part4_toxic_bigram_graph_clean.png")
plt.savefig(final_clean_path, dpi=320, bbox_inches="tight")
# plt.show()

print(f"🖼️ Clean graph saved to: {final_clean_path}")

# -------------------------------------------------
# Step 5 — Summary file
# -------------------------------------------------
with open(os.path.join(output_dir_part4, "part4_summary.txt"), "w") as f:
    f.write("Part 4 — Graph-Based Feature Analysis\n")
    f.write(f"Nodes: {G.number_of_nodes()}\n")
    f.write(f"Edges: {G.number_of_edges()}\n")
    f.write(f"Centrality file: {centrality_path}\n")
    f.write(f"Graph image: {final_clean_path}\n")
    f.write("Orange nodes = words that recur across multiple toxic bigrams (degree >= 2)\n")
    f.write("Blue nodes = words that appear in only one bigram in this subgraph\n")
    f.write("Centrality metrics computed: degree, betweenness, eigenvector\n")

print("✅ Part 4 completed. All outputs saved in 'output_part4'.")


# -------------------------------------------------------------------
# PART 5 — DOCUMENT SIMILARITY AND EMBEDDING ANALYSIS
# -------------------------------------------------------------------
print("--- STARTING PART 5: DOCUMENT SIMILARITY AND EMBEDDING ANALYSIS ---")

input_cleaned_path = os.path.join(output_dir_part2, "part2_cleaned_data.csv")

# Step 1: Load and sample data
df_p5 = pd.read_csv(input_cleaned_path)

# make sure we have an id column
if "id" not in df_p5.columns:
    raise KeyError("Expected column 'id' in cleaned data for Part 5.")

texts = df_p5["cleaned_text"].fillna("").astype(str).tolist()
orig_comments = df_p5["comment_text"].fillna("").astype(str).tolist()
ids = df_p5["id"].astype(str).tolist()

# limit to manageable size
MAX_DOCS = 1500
if len(texts) > MAX_DOCS:
    texts = texts[:MAX_DOCS]
    orig_comments = orig_comments[:MAX_DOCS]
    ids = ids[:MAX_DOCS]
    df_p5 = df_p5.iloc[:MAX_DOCS].copy()

n_docs = len(texts)
print(f" Part 5: running on {n_docs} documents.")

# ------------------------------------------------------------------
# helper: get top / bottom pairs, but now also return the real IDs
# ------------------------------------------------------------------
def get_top_bottom_pairs(sim_matrix, comments, id_list, top_k=10):
    n = sim_matrix.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j, sim_matrix[i, j]))

    pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
    top_pairs = pairs_sorted[:top_k]

    non_zero = [p for p in pairs_sorted[::-1] if p[2] > 0]
    bottom_pairs = non_zero[:top_k] if non_zero else []

    records = []
    for (i, j, score) in top_pairs:
        records.append({
            "pair_type": "most_similar",
            "row_i": i,
            "row_j": j,
            "id_i": id_list[i],
            "id_j": id_list[j],
            "similarity": score,
            "text_i": comments[i][:200],
            "text_j": comments[j][:200],
        })
    for (i, j, score) in bottom_pairs:
        records.append({
            "pair_type": "most_dissimilar",
            "row_i": i,
            "row_j": j,
            "id_i": id_list[i],
            "id_j": id_list[j],
            "similarity": score,
            "text_i": comments[i][:200],
            "text_j": comments[j][:200],
        })
    return records

# -------------------------------------------------
# small helper to write a comment header + append csv
# -------------------------------------------------
def save_with_header(path, df, header_lines):
    """
    path: file to save
    df:   dataframe to append
    header_lines: list of strings (without trailing \n)
    """
    with open(path, "w", encoding="utf-8") as f:
        for line in header_lines:
            f.write(line + "\n")
        df.to_csv(f)

# =================================================
# 5.1 TF-IDF
# =================================================
print("Computing TF-IDF...")
tfidf_vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
tfidf_matrix = tfidf_vectorizer.fit_transform(texts)
tfidf_sim = cosine_similarity(tfidf_matrix)
print(" TF-IDF similarity computed.")

tfidf_sim_df = pd.DataFrame(tfidf_sim, index=ids, columns=ids)
tfidf_sim_path = os.path.join(output_dir_part5, "part5_tfidf_similarity.csv")
tfidf_header = [
    "# Note: This similarity matrix uses the unique comment IDs as both rows and columns.",
    "# Each cell is the cosine similarity between the two comments based on TF-IDF features."
]
save_with_header(tfidf_sim_path, tfidf_sim_df, tfidf_header)
print(f"TF-IDF similarity matrix saved to: {tfidf_sim_path}")

# top/bottom pairs (now includes ids)
tfidf_pairs = get_top_bottom_pairs(tfidf_sim, orig_comments, ids, top_k=10)
tfidf_pairs_df = pd.DataFrame(tfidf_pairs)
tfidf_pairs_path = os.path.join(output_dir_part5, "part5_tfidf_top_pairs.csv")
tfidf_pairs_df.to_csv(tfidf_pairs_path, index=False)
print(f"TF-IDF top/bottom pairs saved to: {tfidf_pairs_path}")

# VISUALISE Task 17 – still use IDs to keep labels short
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.4, "grid.linestyle": "--"})

def plot_similarity_chart(df_pairs, title, color, filename):
    """Draws a clean, numerical ID-based horizontal bar chart with grid lines."""
    plt.figure(figsize=(9, 5))
    plt.barh(df_pairs["pair"], df_pairs["similarity"], color=color, height=0.55)
    plt.gca().invert_yaxis()
    plt.xlabel("Cosine similarity", fontsize=11)
    plt.ylabel("Comment ID pairs", fontsize=11)
    plt.title(title, fontsize=13, pad=12)
    plt.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir_part5, filename), dpi=300, bbox_inches="tight")
    plt.close()

# Prepare display data
most_sim = tfidf_pairs_df[tfidf_pairs_df["pair_type"] == "most_similar"].head(5).copy()
most_dis = tfidf_pairs_df[tfidf_pairs_df["pair_type"] == "most_dissimilar"].head(5).copy()
most_sim["pair"] = most_sim.apply(lambda r: f"{r['id_i']} ↔ {r['id_j']}", axis=1)
most_dis["pair"] = most_dis.apply(lambda r: f"{r['id_i']} ↔ {r['id_j']}", axis=1)

# Plot clean, readable charts
plot_similarity_chart(
    most_sim,
    "TF-IDF: Most Similar Document Pairs",
    color="seagreen",
    filename="part5_tfidf_top_similar_pairs.png",
)

plot_similarity_chart(
    most_dis,
    "TF-IDF: Most Dissimilar (non-zero) Document Pairs",
    color="indianred",
    filename="part5_tfidf_top_dissimilar_pairs.png",
)

# =================================================
# 5.2 WORD2VEC
# =================================================
tokenised = [t.split() for t in texts]
w2v_model = Word2Vec(sentences=tokenised, vector_size=100, window=5, min_count=2, workers=4, sg=1)

def doc_vector(tokens, model, dim=100):
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(dim)
    return np.mean(vecs, axis=0)

doc_vectors = np.vstack([doc_vector(toks, w2v_model, 100) for toks in tokenised])
w2v_sim = cosine_similarity(doc_vectors)
print("Word2Vec similarity computed.")

w2v_sim_df = pd.DataFrame(w2v_sim, index=ids, columns=ids)
w2v_sim_path = os.path.join(output_dir_part5, "part5_word2vec_similarity.csv")
w2v_header = [
    "# Note: Rows and columns are comment IDs.",
    "# Each cell is cosine similarity between the average Word2Vec embeddings of the two comments."
]
save_with_header(w2v_sim_path, w2v_sim_df, w2v_header)
print(f"Word2Vec similarity matrix saved to: {w2v_sim_path}")

w2v_pairs_df = pd.DataFrame(get_top_bottom_pairs(w2v_sim, orig_comments, ids, top_k=10))
w2v_pairs_path = os.path.join(output_dir_part5, "part5_word2vec_top_pairs.csv")
w2v_pairs_df.to_csv(w2v_pairs_path, index=False)
print(f"Word2Vec top/bottom pairs saved to: {w2v_pairs_path}")

# =================================================
# 5.3 BERT (if available)
# =================================================
bert_sim = None
if SENTENCE_TRANSFORMERS_AVAILABLE:
    bert_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    bert_embs = bert_model.encode(texts, show_progress_bar=False)
    bert_embs = np.array(bert_embs)
    bert_sim = cosine_similarity(bert_embs)
    print("BERT similarity computed.")

    bert_sim_df = pd.DataFrame(bert_sim, index=ids, columns=ids)
    bert_sim_path = os.path.join(output_dir_part5, "part5_bert_similarity.csv")
    bert_header = [
        "# Note: Rows and columns are comment IDs.",
        "# Each cell is cosine similarity between BERT sentence embeddings of the two comments."
    ]
    save_with_header(bert_sim_path, bert_sim_df, bert_header)
    print(f"BERT similarity matrix saved to: {bert_sim_path}")

    bert_pairs_df = pd.DataFrame(get_top_bottom_pairs(bert_sim, orig_comments, ids, top_k=10))
    bert_pairs_path = os.path.join(output_dir_part5, "part5_bert_top_pairs.csv")
    bert_pairs_df.to_csv(bert_pairs_path, index=False)
    print(f"BERT top/bottom pairs saved to: {bert_pairs_path}")
else:
    print("BERT step skipped — sentence-transformers not installed.")

# =================================================
# 5.4 Comparison CSV (ID-based)
# =================================================
pairs_for_compare = []
MAX_COMPARE = 200
count = 0
for i in range(n_docs):
    for j in range(i + 1, n_docs):
        row = {
            "row_i": i,
            "row_j": j,
            "id_i": ids[i],
            "id_j": ids[j],
            "tfidf_sim": float(tfidf_sim[i, j]),
            "word2vec_sim": float(w2v_sim[i, j]),
        }
        if bert_sim is not None:
            row["bert_sim"] = float(bert_sim[i, j])
        else:
            row["bert_sim"] = None
        pairs_for_compare.append(row)
        count += 1
        if count >= MAX_COMPARE:
            break
    if count >= MAX_COMPARE:
        break

compare_df = pd.DataFrame(pairs_for_compare)
compare_path = os.path.join(output_dir_part5, "part5_similarity_comparison.csv")
# header for comparison too
with open(compare_path, "w", encoding="utf-8") as f:
    f.write("# ID-based similarity comparison across TF-IDF, Word2Vec, and (if available) BERT.\n")
    f.write("# Each row_i / row_j is the row position in this run; id_i / id_j are the actual comment IDs.\n")
    compare_df.to_csv(f, index=False)
print(f"Similarity comparison (ID-based) saved to: {compare_path}")

print(f"\n--- PART 5 COMPLETE ---\n")


# -------------------------------------------------------------------
# PART 6 — ADVANCED VISUALIZATION AND INSIGHTS
# -------------------------------------------------------------------
print("--- STARTING PART 6: ADVANCED VISUALIZATION AND INSIGHTS ---")

# Step 0: I/O setup (paths relative to outputs)
input_part2 = os.path.join(output_dir_part2, "part2_cleaned_data.csv")
input_part5_tfidf = os.path.join(output_dir_part5, "part5_tfidf_similarity.csv")
input_part5_w2v = os.path.join(output_dir_part5, "part5_word2vec_similarity.csv")
input_part5_bert = os.path.join(output_dir_part5, "part5_bert_similarity.csv")

# Helper: load similarity matrix and normalise index
def safe_load_sim(path):
    if not os.path.exists(path):
        return None
    df_sim = pd.read_csv(path, index_col=0, comment='#')
    def to_int(x):
        if isinstance(x, str) and ":" in x:
            return int(x.split(":")[0].strip())
        try:
            return int(x)
        except ValueError:
            return x
    df_sim.index = [to_int(ix) for ix in df_sim.index]
    df_sim.columns = [to_int(c) for c in df_sim.columns]
    return df_sim

# Step 1: load data and labels
df_p6 = pd.read_csv(input_part2)
df_p6["toxic_any"] = (df_p6[label_cols].sum(axis=1) > 0).astype(int)

tfidf_sim = safe_load_sim(input_part5_tfidf)
w2v_sim = safe_load_sim(input_part5_w2v)
bert_sim = safe_load_sim(input_part5_bert)
print("Part 6: data and similarity matrices loaded.")

# Step 2: clean, readable heatmap (Task 24)
def plot_heatmap(matrix, title, filename, max_docs=50):
    m = matrix.iloc[:max_docs, :max_docs].copy()
    m.index = list(range(len(m)))
    m.columns = list(range(len(m)))

    plt.figure(figsize=(8, 6))
    ax = sns.heatmap(m, cmap="coolwarm", cbar=True, square=True)
    plt.title(title, fontsize=13, pad=10)
    plt.xlabel("Document index", fontsize=11)
    plt.ylabel("Document index", fontsize=11)

    step = 5 if len(m) > 25 else 1
    ax.set_xticks(range(0, len(m), step))
    ax.set_yticks(range(0, len(m), step))
    ax.set_xticklabels(range(0, len(m), step))
    ax.set_yticklabels(range(0, len(m), step))

    plt.tight_layout()
    out_path = os.path.join(output_dir_part6, filename)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

if tfidf_sim is not None:
    plot_heatmap(tfidf_sim, "TF-IDF Document Similarity (first 50)", "part6_tfidf_heatmap.png")
if w2v_sim is not None:
    plot_heatmap(w2v_sim, "Word2Vec Document Similarity (first 50)", "part6_word2vec_heatmap.png")
if bert_sim is not None:
    plot_heatmap(bert_sim, "BERT Document Similarity (first 50)", "part6_bert_heatmap.png")
print("Heatmaps saved.")

# Step 3: Improved, annotated network visualisation (Task 25)
if tfidf_sim is not None:
    sim_vals = tfidf_sim.values.copy()
    np.fill_diagonal(sim_vals, 0)
    n = sim_vals.shape[0]
    threshold = 0.5

    G_p6 = nx.Graph()
    for i in range(n):
        for j in range(i + 1, n):
            if sim_vals[i, j] > threshold:
                G_p6.add_edge(i, j, weight=sim_vals[i, j])

    nodes_in_graph = list(G_p6.nodes())
    if nodes_in_graph:
        degrees = dict(G_p6.degree())
        node_sizes = [degrees[node] * 28 + 45 for node in nodes_in_graph]
        toxic_map = df_p6["toxic_any"].iloc[:n].to_dict()
        node_colors = [
            "tomato" if toxic_map.get(node, 0) == 1 else "steelblue"
            for node in nodes_in_graph
        ]

        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G_p6, k=0.38, seed=42)

        nx.draw_networkx_edges(
            G_p6, pos, width=0.6, alpha=0.25, edge_color="#888888",
        )
        nx.draw_networkx_nodes(
            G_p6, pos, nodelist=nodes_in_graph, node_size=node_sizes,
            node_color=node_colors, alpha=0.9, linewidths=0.4, edgecolors="white",
        )

        plt.title(
            "TF-IDF Document Similarity Network (edges > 0.5)\nRed = Toxic, Blue = Non-Toxic",
            fontsize=13, pad=10,
        )
        plt.axis("off")

        legend_handles = [
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="steelblue", markersize=9, label="Non-Toxic"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="tomato", markersize=9, label="Toxic"),
        ]
        plt.legend(handles=legend_handles, title="Comment Type", loc="upper right", frameon=True, framealpha=0.9)

        plt.figtext(
            0.01, 0.03, "Nodes = comments, edges = high TF-IDF similarity.\nBigger nodes are more connected (repeated wording).",
            ha="left", va="bottom", fontsize=9, color="#444444",
        )
        plt.figtext(
            0.01, 0.005, "The goal is to visually demonstrate relationships between comments "
            "in the dataset based on how similar their wording or content is.",
            ha="left", va="bottom", fontsize=9, color="#444444",
        )

        net_path = os.path.join(output_dir_part6, "part6_tfidf_network.png")
        plt.tight_layout()
        plt.savefig(net_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Annotated TF-IDF similarity network saved: {net_path}")
    else:
        print(" TF-IDF similarity not available/network too sparse to visualise.")
else:
    print(" TF-IDF similarity not available, skipping network.")

# Step 4: Clustering toxic vs non-toxic (Task 26)
if tfidf_sim is not None:
    reduced_sim = tfidf_sim.values.copy()
    if reduced_sim.shape[0] > MAX_DOCS:
        reduced_sim = reduced_sim[:MAX_DOCS, :MAX_DOCS]

    pca = PCA(n_components=2, random_state=42)
    reduced = pca.fit_transform(reduced_sim)

    df_cluster = pd.DataFrame(reduced, columns=["PC1", "PC2"])
    df_cluster["toxic_any"] = df_p6["toxic_any"].iloc[:len(df_cluster)].values

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_cluster, x="PC1", y="PC2", hue="toxic_any", hue_order=[0, 1],
        palette={0: "steelblue", 1: "tomato"}, alpha=0.75, s=30,
    )

    plt.title("Toxic vs Non-Toxic Clustering (TF-IDF Similarity → PCA)", fontsize=12)
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    legend_labels = ["Non-Toxic", "Toxic"]
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", label=legend_labels[0],
                   markerfacecolor="steelblue", markersize=8),
        plt.Line2D([0], [0], marker="o", color="w", label=legend_labels[1],
                   markerfacecolor="tomato", markersize=8)
    ]
    plt.legend(handles=handles, title="Toxicity", loc="best")

    plt.tight_layout()
    clus_path = os.path.join(output_dir_part6, "part6_tfidf_clustering.png")
    plt.savefig(clus_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Clustering plot saved: {clus_path}")
else:
    print(" TF-IDF similarity not available, skipping clustering.")


# Step 5: Summary / Insights (Task 27)
summary_path = os.path.join(output_dir_part6, "part6_summary.txt")
with open(summary_path, "w") as f:
    f.write("Part 6 — Advanced Visualization and Insights\n")
    f.write("Tasks: 24–27\n\n")
    f.write("Generated visual outputs: ...\n")
    f.write("\nInterpretation notes: ...\n")

print(f"\n--- PART 6 COMPLETE ---")
print("\nALL PARTS COMBINED AND COMPLETED SUCCESSFULLY. Check the 'output_partX' directories for results.")