from src.features.skill_matcher import calculate_skill_score


resume = """
I am an AI Engineer with experience in Python,
machine learning, deep learning, TensorFlow,
SQL and data science.
"""


job_skills = """
Python, Machine Learning, TensorFlow, Java,
React, SQL
"""


score, matched_skills = calculate_skill_score(
    resume,
    job_skills
)


print("=" * 60)
print("SMARTHIRE - SKILL MATCH TEST")
print("=" * 60)

print("\nResume skills found in job:")

for skill in sorted(matched_skills):
    print("-", skill)

print(
    f"\nSkill Match Score: {score:.2%}"
)