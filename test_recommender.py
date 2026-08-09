from src.models.recommender import JobRecommender


print("=" * 60)
print("SMARTHIRE - RECOMMENDER TEST")
print("=" * 60)


# Create recommender
recommender = JobRecommender()


# Get recommendations
recommendations = recommender.recommend_jobs(
    resume_index=0,
    top_n=10
)


print("\nResume:")
print(
    recommender.resumes.iloc[0]["Category"]
)


print("\nTOP 10 RECOMMENDED JOBS")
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
        f"   Match Score: "
        f"{job['match_score']:.4f}"
    )