import os
import fitz  # PyMuPDF
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
DATASET_ROOT = "KDSH_2025_Dataset"
REF_DIR = os.path.join(DATASET_ROOT, "Reference")
TEST_DIR = os.path.join(DATASET_ROOT, "Papers")

print(">>> Loading SBERT Model...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# --- 1. FEATURE ENGINEERING (The "Secret Sauce") ---
def get_quality_features(text):
    """
    Extracts explicit signals of 'Academic Rigor' that embeddings miss.
    Returns: [math_density, has_metrics, word_complexity, section_structure]
    """
    text_lower = text.lower()
    
    # Feature A: Math Density (Count of digits and math symbols)
    # Good papers have quantitative results.
    math_chars = sum(c.isdigit() or c in "+-*/%=<>" for c in text)
    math_density = math_chars / (len(text) + 1)
    
    # Feature B: Metric Presence (Binary)
    # Does it mention standard performance metrics?
    metrics = ["accuracy", "f1", "precision", "recall", "mse", "auc", "state-of-the-art", "outperform"]
    has_metric = 1.0 if any(m in text_lower for m in metrics) else 0.0
    
    # Feature C: Word Complexity (Avg word length)
    # Academic writing uses longer, specific words.
    words = text.split()
    avg_len = sum(len(w) for w in words) / (len(words) + 1)
    
    # Feature D: Structure Markers (Binary)
    # Does it have standard academic sections?
    markers = ["abstract", "introduction", "method", "result", "conclusion"]
    structure_score = sum(1 for m in markers if m in text_lower) / 5.0
    
    return [math_density, has_metric, avg_len, structure_score]

def extract_text_from_pdf(pdf_path):
    """Reads first 2 pages (Abstract + Intro)."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc[:2]: 
            text += page.get_text()
        return text
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
        return ""

# --- 2. TRAINING PHASE (Building the Hybrid Model) ---
print("\n>>> Training Hybrid Classifier on Reference Data...")

X_train_features = [] # Stores concatenated [Vector + Quality]
y_train_labels = []   # 1 = Publishable, 0 = Non-Publishable
conf_prototypes = {}  # For routing publishable papers (CVPR vs NeurIPS)

# 2a. Load Non-Publishable (Label 0)
reject_dir = os.path.join(REF_DIR, "Non-Publishable")
if os.path.exists(reject_dir):
    for f in os.listdir(reject_dir):
        if f.endswith(".pdf"):
            text = extract_text_from_pdf(os.path.join(reject_dir, f))
            if text:
                vec = embedder.encode(text)
                qual = get_quality_features(text)
                
                # Combine features
                combined = np.hstack((vec, qual))
                X_train_features.append(combined)
                y_train_labels.append(0)

# 2b. Load Publishable (Label 1) & Build Conference Prototypes
pub_dir = os.path.join(REF_DIR, "Publishable")
if os.path.exists(pub_dir):
    for conf in os.listdir(pub_dir):
        conf_path = os.path.join(pub_dir, conf)
        if os.path.isdir(conf_path):
            conf_vectors = []
            for f in os.listdir(conf_path):
                if f.endswith(".pdf"):
                    text = extract_text_from_pdf(os.path.join(conf_path, f))
                    if text:
                        vec = embedder.encode(text)
                        qual = get_quality_features(text)
                        
                        # Add to Training Data
                        combined = np.hstack((vec, qual))
                        X_train_features.append(combined)
                        y_train_labels.append(1)
                        
                        # Add to Conference Prototype Calculation
                        conf_vectors.append(vec)
            
            # Compute Centroid for this conference
            if conf_vectors:
                conf_prototypes[conf] = np.mean(conf_vectors, axis=0)

# 2c. Train the Classifier
X_train = np.array(X_train_features)
y_train = np.array(y_train_labels)

# Normalize features (Crucial because 'Vectors' and 'Word Count' have different scales)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Logistic Regression with class weight balanced (handling 5 rejects vs 10 accepts)
classifier = LogisticRegression(class_weight='balanced', random_state=42)
classifier.fit(X_train_scaled, y_train)
print("   [+] Classifier Trained successfully.")

# --- 3. INFERENCE PHASE (Processing Unknown Papers) ---
print(f"\n>>> Processing Papers from {TEST_DIR}...")

results = []
paper_files = sorted([f for f in os.listdir(TEST_DIR) if f.endswith(".pdf")])

for f in paper_files:
    path = os.path.join(TEST_DIR, f)
    text = extract_text_from_pdf(path)
    
    if not text:
        continue
        
    # 1. Build Features
    vec = embedder.encode(text)
    qual = get_quality_features(text)
    combined = np.hstack((vec, qual))
    
    # 2. Scale & Predict Publishability
    combined_scaled = scaler.transform([combined])
    prob_publish = classifier.predict_proba(combined_scaled)[0][1]
    is_publishable = prob_publish > 0.5
    
    # 3. If Publishable, Route to Conference
    predicted_conf = "N/A"
    conf_confidence = 0.0
    
    if is_publishable:
        best_score = -1
        for conf_name, proto_vec in conf_prototypes.items():
            # Compare ONLY the vector part (semantic similarity)
            score = cosine_similarity([vec], [proto_vec])[0][0]
            if score > best_score:
                best_score = score
                predicted_conf = conf_name
        conf_confidence = best_score

    results.append({
        "Paper ID": f,
        "Publishable": "Yes" if is_publishable else "No",
        "Conference": predicted_conf,
        "Publish_Prob": round(prob_publish, 3),
        "Conf_Confidence": round(conf_confidence, 3)
    })
    
    if len(results) % 10 == 0:
        print(f"   Processed {len(results)}/{len(paper_files)}...")

# --- 4. SAVE RESULTS ---
df_res = pd.DataFrame(results)
output_file = "Hybrid_Predictions.csv"
df_res.to_csv(output_file, index=False)

print(f"\n>>> DONE! Saved predictions to {output_file}")
print(df_res.head(10))