import os
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- CONFIGURATION ---
# Ensure your folder is named exactly this
DATASET_ROOT = "KDSH_2025_Dataset"
REF_DIR = os.path.join(DATASET_ROOT, "Reference")
TEST_DIR = os.path.join(DATASET_ROOT, "Papers")

# Load a pre-trained model designed for semantic search
# 'all-MiniLM-L6-v2' is fast and highly accurate for few-shot tasks
print(">>> Loading AI Model (SBERT)...")
model = SentenceTransformer('all-MiniLM-L6-v2')

# --- STEP 1: HELPER FUNCTIONS ---
def extract_text_from_pdf(pdf_path):
    """Reads the first 2 pages of a PDF (Abstract + Intro are usually enough)."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        # We only need the first 2 pages to capture the core idea & abstract
        for page in doc[:2]: 
            text += page.get_text()
        return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

# --- STEP 2: BUILD PROTOTYPES (TRAINING) ---
print(">>> Building Class Prototypes from Reference folder...")

prototypes = {}  # Stores { 'Label': Vector }

# 2a. Process Non-Publishable (The "Reject" Anchor)
reject_dir = os.path.join(REF_DIR, "Non-Publishable")
reject_vectors = []

if os.path.exists(reject_dir):
    for f in os.listdir(reject_dir):
        if f.endswith(".pdf"):
            text = extract_text_from_pdf(os.path.join(reject_dir, f))
            if text:
                reject_vectors.append(model.encode(text))

if reject_vectors:
    # The "Reject Centroid" is the average of all bad papers
    prototypes['Non-Publishable'] = np.mean(reject_vectors, axis=0)
    print(f"   [+] Learned 'Non-Publishable' from {len(reject_vectors)} papers")

# 2b. Process Publishable (Subfolders: CVPR, NeurIPS, etc.)
pub_dir = os.path.join(REF_DIR, "Publishable")
if os.path.exists(pub_dir):
    for conf_name in os.listdir(pub_dir):
        conf_path = os.path.join(pub_dir, conf_name)
        if os.path.isdir(conf_path):
            conf_vectors = []
            for f in os.listdir(conf_path):
                if f.endswith(".pdf"):
                    text = extract_text_from_pdf(os.path.join(conf_path, f))
                    if text:
                        conf_vectors.append(model.encode(text))
            
            if conf_vectors:
                # The "Conference Centroid"
                prototypes[conf_name] = np.mean(conf_vectors, axis=0)
                print(f"   [+] Learned '{conf_name}' from {len(conf_vectors)} papers")

# --- STEP 3: CLASSIFY UNKNOWN PAPERS (INFERENCE) ---
print("\n>>> Classifying 135 Papers in 'Papers' folder...")

results = []
# Get list of P001.pdf ... P135.pdf
if os.path.exists(TEST_DIR):
    paper_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith(".pdf")])
else:
    print(f"Error: {TEST_DIR} not found.")
    paper_files = []

for f in paper_files:
    text = extract_text_from_pdf(os.path.join(TEST_DIR, f))
    if not text:
        continue
        
    # Vectorize the unknown paper
    paper_vec = model.encode(text)
    
    # Calculate similarity to all prototypes
    best_score = -1
    best_label = "Unknown"
    
    # Compare against known categories
    for label, proto_vec in prototypes.items():
        # Reshape for sklearn cosine_similarity
        sim = cosine_similarity([paper_vec], [proto_vec])[0][0]
        
        if sim > best_score:
            best_score = sim
            best_label = label
            
    # Logic: Is it Publishable?
    is_publishable = "Yes" if best_label != "Non-Publishable" else "No"
    conference = best_label if is_publishable == "Yes" else "N/A"
    
    results.append({
        "Paper ID": f,
        "Publishable": is_publishable,
        "Predicted Conference": conference,
        "Confidence": round(best_score, 3)
    })
    
    # Simple progress bar
    if len(results) % 10 == 0:
        print(f"   Processed {len(results)}/{len(paper_files)} papers...")

# --- STEP 4: SAVE REPORT ---
if results:
    df_res = pd.DataFrame(results)
    df_res.to_csv("Transformer_Predictions.csv", index=False)
    print("\n>>> SUCCESS! Predictions saved to 'Transformer_Predictions.csv'")
    print(df_res.head())
else:
    print("\n>>> No papers processed.")