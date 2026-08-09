
"""SmartHire - AI Job Recommendation Application."""

import streamlit as st

from src.models.recommender import JobRecommender


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="SmartHire - AI Job Matcher",
    page_icon="💼",
    layout="wide",
)


# ---------------------------------------------------------
# Load recommender
# ---------------------------------------------------------

@st.cache_resource
def load_recommender():
    """Load the trained SmartHire recommendation engine."""
    return JobRecommender()


try:
    recommender = load_recommender()
except Exception as e:
    st.error("Unable to load the SmartHire recommendation engine.")
    st.exception(e)
    st.stop()


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.title("💼 SmartHire")
st.subheader("AI-Powered Resume & Job Matching")

st.write(
    "SmartHire recommends jobs by combining "
    "TF-IDF similarity, skill matching, and job-title relevance."
)

st.divider()


# ---------------------------------------------------------
# Resume selection
# ---------------------------------------------------------

st.header("📄 Select Resume")

resume_count = len(recommender.resumes)

resume_options = list(range(resume_count))

resume_index = st.selectbox(
    "Choose a resume from the dataset:",
    resume_options,
    format_func=lambda i: (
        f"Resume {i + 1} — "
        f"{recommender.resumes.iloc[i]['Category']}"
    ),
)


# ---------------------------------------------------------
# Resume information
# ---------------------------------------------------------

resume = recommender.resumes.iloc[resume_index]

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Resume Index",
        resume_index,
    )

with col2:
    st.metric(
        "Resume Category",
        str(resume["Category"]),
    )

with st.expander("View Resume Text"):
    st.write(str(resume["text"]))


st.divider()


# ---------------------------------------------------------
# Recommendation settings
# ---------------------------------------------------------

st.header("🎯 Job Recommendations")

top_n = st.slider(
    "Number of jobs to recommend",
    min_value=5,
    max_value=20,
    value=10,
)


# ---------------------------------------------------------
# Generate recommendations
# ---------------------------------------------------------

if st.button(
    "🚀 Find Matching Jobs",
    type="primary",
    use_container_width=True,
):

    with st.spinner("Analyzing resume and matching jobs..."):

        recommendations = recommender.recommend_jobs(
            resume_index=resume_index,
            top_n=top_n,
        )

    st.success(
        f"Found {len(recommendations)} matching jobs."
    )

    # -----------------------------------------------------
    # Display recommendations
    # -----------------------------------------------------

    for number, job in enumerate(
        recommendations,
        start=1,
    ):

        st.markdown(
            f"### {number}. {job['title']}"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.write(
                f"**🏢 Company:** {job['company']}"
            )

        with col2:
            st.write(
                f"**📍 Location:** {job['location']}"
            )

        with col3:
            st.write(
                f"**📊 Match:** "
                f"{job['match_score'] * 100:.2f}%"
            )

        st.write(
            f"**Skills:** {job['skills']}"
        )

        st.write(
            f"**Experience:** {job['experience']}"
        )

        # Score breakdown
        with st.expander("View Match Details"):

            score_col1, score_col2, score_col3 = st.columns(3)

            with score_col1:
                st.metric(
                    "TF-IDF",
                    f"{job['tfidf_score'] * 100:.2f}%",
                )

            with score_col2:
                st.metric(
                    "Skill Match",
                    f"{job['skill_score'] * 100:.2f}%",
                )

            with score_col3:
                st.metric(
                    "Title Relevance",
                    f"{job['title_score'] * 100:.2f}%",
                )

            matched = job.get(
                "matched_skills",
                [],
            )

            if matched:
                st.write(
                    "**✅ Matched Skills:** "
                    + ", ".join(matched)
                )
            else:
                st.write(
                    "**Matched Skills:** None"
                )

        st.divider()


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.caption(
    "SmartHire | AI-powered resume and job recommendation system"
)
