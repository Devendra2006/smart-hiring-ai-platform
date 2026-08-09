from src.models.recommender import JobRecommender


recommender = JobRecommender()


# First AI Engineer resume
resume_index = recommender.resumes.index[
    recommender.resumes["Category"] == "AI Engineer"
][0]


recommendations = recommender.recommend_jobs(
    resume_index=resume_index,
    top_n=10
)


print("=" * 70)
print("SMARTHIRE - HYBRID RECOMMENDER")
print("=" * 70)

print(
    "\nResume:",
    recommender.resumes.loc[
        resume_index,
        "Category"
    ]
)


print("\nTOP 10 JOBS")
print("=" * 70)


for rank, job in enumerate(
    recommendations,
    start=1
):

    print(
        f"\n{rank}. {job['title']}"
    )

    print(
        f"   Company: {job['company']}"
    )

    print(
        f"   TF-IDF: {job['tfidf_score']:.4f}"
    )

    print(
        f"   Skills: {job['skill_score']:.4f}"
    )

    print(
        f"   Title: {job['title_score']:.4f}"
    )

    print(
        f"   FINAL MATCH: "
        f"{job['match_score']:.4f}"
    )

    print(
        f"   Matched skills: "
        f"{', '.join(job['matched_skills'])}"
    )