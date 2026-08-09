import joblib
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

resumes = pd.read_csv(
    "data/processed/resumes_clean.csv"
)

jobs = pd.read_csv(
    "data/processed/jobs_clean.csv"
)


# --------------------------------------------------
# 2. Load TF-IDF matrices
# --------------------------------------------------

resume_matrix = load_npz(
    "models/resume_tfidf.npz"
)

job_matrix = load_npz(
    "models/job_tfidf.npz"
)


print("=" * 60)
print("SMARTHIRE - RESUME JOB MATCHING")
print("=" * 60)

print("\nResume matrix:", resume_matrix.shape)
print("Job matrix:", job_matrix.shape)


# --------------------------------------------------
# 3. Select one resume
# --------------------------------------------------

resume_index = 0

resume_vector = resume_matrix[resume_index]


print("\nResume category:")
print(resumes.iloc[resume_index]["Category"])


# --------------------------------------------------
# 4. Calculate similarity
# --------------------------------------------------

similarities = cosine_similarity(
    resume_vector,
    job_matrix
).flatten()


print("\nSimilarity calculation completed.")


# --------------------------------------------------
# 5. Get top 10 jobs
# --------------------------------------------------

top_indices = similarities.argsort()[-10:][::-1]


# --------------------------------------------------
# 6. Display recommendations
# --------------------------------------------------

print("\nTOP 10 JOB RECOMMENDATIONS")
print("=" * 60)

for rank, index in enumerate(top_indices, start=1):

    job = jobs.iloc[index]

    score = similarities[index]

    print(
        f"\n{rank}. {job['title']}"
    )

    print(
        f"   Company: {job['company']}"
    )

    print(
        f"   Location: {job['location']}"
    )

    print(
        f"   Skills: {job['skills']}"
    )

    print(
        f"   Match Score: {score:.4f}"
    )