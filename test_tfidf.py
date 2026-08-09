import os
import joblib
import pandas as pd
from scipy.sparse import save_npz

from src.features.text_features import fit_tfidf


# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

resume_path = "data/processed/resumes_clean.csv"
job_path = "data/processed/jobs_clean.csv"

resumes = pd.read_csv(resume_path)
jobs = pd.read_csv(job_path)

print("=" * 60)
print("SMARTHIRE - TF-IDF MATRICES")
print("=" * 60)

print(f"\nResumes loaded: {len(resumes):,}")
print(f"Jobs loaded: {len(jobs):,}")


# --------------------------------------------------
# 2. Extract text
# --------------------------------------------------

resume_text = resumes["text"].fillna("").astype(str)
job_text = jobs["text"].fillna("").astype(str)


# --------------------------------------------------
# 3. Combine text for shared vocabulary
# --------------------------------------------------

all_text = pd.concat(
    [resume_text, job_text],
    ignore_index=True
)


# --------------------------------------------------
# 4. Train TF-IDF
# --------------------------------------------------

all_matrix, vectorizer = fit_tfidf(all_text)

print("\nTF-IDF matrix created:")
print("Shape:", all_matrix.shape)


# --------------------------------------------------
# 5. Split back into resume and job matrices
# --------------------------------------------------

resume_count = len(resumes)

resume_matrix = all_matrix[:resume_count]
job_matrix = all_matrix[resume_count:]


print("\nResume TF-IDF matrix:")
print(resume_matrix.shape)

print("\nJob TF-IDF matrix:")
print(job_matrix.shape)


# --------------------------------------------------
# 6. Create model directory
# --------------------------------------------------

os.makedirs("models", exist_ok=True)


# --------------------------------------------------
# 7. Save vectorizer
# --------------------------------------------------

joblib.dump(
    vectorizer,
    "models/tfidf.pkl"
)


# --------------------------------------------------
# 8. Save sparse matrices
# --------------------------------------------------

save_npz(
    "models/resume_tfidf.npz",
    resume_matrix
)

save_npz(
    "models/job_tfidf.npz",
    job_matrix
)


# --------------------------------------------------
# 9. Print saved files
# --------------------------------------------------

print("\nSaved files:")

print("models/tfidf.pkl")
print("models/resume_tfidf.npz")
print("models/job_tfidf.npz")


print("\n" + "=" * 60)
print("STEP 4.8 COMPLETED")
print("=" * 60)