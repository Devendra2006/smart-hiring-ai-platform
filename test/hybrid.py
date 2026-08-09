import sys
from pathlib import Path

# Add SmartHire project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


from src.models.recommender import JobRecommender


print("=" * 70)
print("SMARTHIRE - HYBRID RECOMMENDER TEST")
print("=" * 70)


# Load recommender
recommender = JobRecommender()


# Find AI Engineer resume
ai_indices = recommender.resumes.index[
    recommender.resumes["Category"] == "AI Engineer"
]


if len(ai_indices) == 0:
    print("No AI Engineer resume found.")
    raise SystemExit


resume_index = ai_indices[0]


print()
print("Resume index:", resume_index)

print(
    "Category:",
    recommender.resumes.loc[
        resume_index,
        "Category"
    ]
)


# Get recommendations
recommendations = recommender.recommend_jobs(
    resume_index=resume_index,
    top_n=10
)


print()
print("# TOP 10 JOB RECOMMENDATIONS")
print("=" * 70)


for rank, job in enumerate(
    recommendations,
    start=1
):

    print()
    print(
        f"{rank}. {job['title']}"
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
        f"   TF-IDF Score: "
        f"{job['tfidf_score']:.4f}"
    )

    print(
        f"   Skill Score: "
        f"{job['skill_score']:.4f}"
    )

    print(
        f"   Title Score: "
        f"{job['title_score']:.4f}"
    )

    print(
        f"   FINAL MATCH: "
        f"{job['match_score']:.4f}"
    )

    if job["matched_skills"]:
        print(
            "   Matched skills:",
            ", ".join(
                job["matched_skills"]
            )
        )
    else:
        print(
            "   Matched skills: None"
        )