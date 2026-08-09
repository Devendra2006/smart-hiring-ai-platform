from src.models.recommender import JobRecommender


print("=" * 60)
print("SMARTHIRE - AI ENGINEER RECOMMENDER TEST")
print("=" * 60)


# Load recommender
recommender = JobRecommender()


# Find the first AI Engineer resume
matching_indices = recommender.resumes.index[
    recommender.resumes["Category"] == "AI Engineer"
]

resume_index = matching_indices[0]


print("\nResume index:", resume_index)
print(
    "Category:",
    recommender.resumes.loc[resume_index, "Category"]
)


# Get top 5 recommendations
recommendations = recommender.recommend_jobs(
    resume_index=resume_index,
    top_n=5
)


print("\nTOP 5 JOB RECOMMENDATIONS")
print("=" * 60)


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
        f"   Location: {job['location']}"
    )

    print(
        f"   Skills: {job['skills']}"
    )

    print(
        f"   Match Score: {job['match_score']:.4f}"
    )