
"""SmartHire hybrid job recommendation engine.

Combines:
    1. TF-IDF similarity
    2. Skill matching
    3. Job-title relevance

Final score:
    60% TF-IDF
    30% Skills
    10% Title relevance
"""

import re

import joblib
import pandas as pd

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from src.features.skill_matcher import calculate_skill_score


class JobRecommender:
    """Recommend jobs using TF-IDF, skills, and title relevance."""

    # ---------------------------------------------------------
    # Generic title words
    # ---------------------------------------------------------
    # These words are too common to determine whether a job
    # actually matches the candidate's career area.

    GENERIC_TITLE_WORDS = {
        "engineer",
        "engineering",
        "developer",
        "development",
        "senior",
        "junior",
        "associate",
        "analyst",
        "specialist",
        "architect",
        "architecture",
        "lead",
        "manager",
        "executive",
        "officer",
        "consultant",
        "consulting",
        "technical",
        "technology",
        "software",
        "system",
        "systems",
        "it",
        "role",
        "job",
        "professional",
        "trainee",
        "intern",
        "internship",
    }

    # ---------------------------------------------------------
    # Words that should NOT be treated as useful skills.
    # ---------------------------------------------------------

    INVALID_SKILLS = {
        "",
        "a",
        "an",
        "the",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
        "it",
        "architecture",
        "design",
        "medical",
        "management",
        "application programming",
        "network administration",
        "dba",
        "ites",
        "hardware",
    }

    # ---------------------------------------------------------
    # Related career-domain words.
    # ---------------------------------------------------------
    # This helps title matching understand that:
    #
    # AI Engineer
    # Machine Learning Engineer
    # Data Scientist
    # Computer Vision Engineer
    #
    # belong to related areas.

    TITLE_GROUPS = {
        "ai": {
            "ai",
            "artificial",
            "intelligence",
        },
        "machine_learning": {
            "machine",
            "learning",
            "ml",
        },
        "data_science": {
            "data",
            "science",
            "scientist",
        },
        "deep_learning": {
            "deep",
            "learning",
        },
        "nlp": {
            "nlp",
            "natural",
            "language",
            "processing",
        },
        "computer_vision": {
            "computer",
            "vision",
            "image",
            "imaging",
        },
        "analytics": {
            "analytics",
            "analyst",
        },
        "software": {
            "software",
            "programming",
            "developer",
            "development",
        },
        "database": {
            "database",
            "sql",
            "db",
            "dba",
        },
        "cloud": {
            "cloud",
            "aws",
            "azure",
            "gcp",
        },
        "network": {
            "network",
            "networking",
        },
        "security": {
            "security",
            "cybersecurity",
            "cyber",
        },
    }

    # ---------------------------------------------------------
    # Constructor
    # ---------------------------------------------------------

    def __init__(
        self,
        resume_data_path="data/processed/resumes_clean.csv",
        job_data_path="data/processed/jobs_clean.csv",
        resume_matrix_path="models/resume_tfidf.npz",
        job_matrix_path="models/job_tfidf.npz",
        vectorizer_path="models/tfidf.pkl",
    ):
        """Load SmartHire data and trained models."""

        self.resumes = pd.read_csv(
            resume_data_path
        )

        self.jobs = pd.read_csv(
            job_data_path
        )

        self.resume_matrix = load_npz(
            resume_matrix_path
        )

        self.job_matrix = load_npz(
            job_matrix_path
        )

        self.vectorizer = joblib.load(
            vectorizer_path
        )

        # -----------------------------------------------------
        # Validate row counts
        # -----------------------------------------------------

        if len(self.resumes) != self.resume_matrix.shape[0]:
            raise ValueError(
                "Resume data and resume TF-IDF matrix "
                "have different row counts."
            )

        if len(self.jobs) != self.job_matrix.shape[0]:
            raise ValueError(
                "Job data and job TF-IDF matrix "
                "have different row counts."
            )

        # -----------------------------------------------------
        # Validate feature counts
        # -----------------------------------------------------

        if self.resume_matrix.shape[1] != self.job_matrix.shape[1]:
            raise ValueError(
                "Resume and job TF-IDF matrices "
                "have different feature counts."
            )

    # =========================================================
    # Text helpers
    # =========================================================

    @staticmethod
    def _tokenize(text):
        """Convert text into clean lowercase tokens."""

        text = str(text).lower()

        # Keep letters, numbers, #, + and .
        text = re.sub(
            r"[^a-z0-9+#.]+",
            " ",
            text
        )

        return {
            token
            for token in text.split()
            if len(token) > 1
        }

    # =========================================================
    # Skill helpers
    # =========================================================

    @classmethod
    def _valid_job_skills(cls, job_skills):
        """Return only meaningful skills from a job listing."""

        if job_skills is None:
            return set()

        text = str(job_skills).strip()

        if not text:
            return set()

        # Skills may be separated by comma, semicolon or pipe.
        parts = re.split(
            r"[,;|]+",
            text
        )

        valid = set()

        for part in parts:

            skill = part.strip().lower()

            if not skill:
                continue

            if skill in cls.INVALID_SKILLS:
                continue

            # Ignore one-character skills.
            if len(skill) == 1:
                continue

            valid.add(skill)

        return valid

    @classmethod
    def _calculate_safe_skill_score(
        cls,
        resume_text,
        job_skills
    ):
        """
        Calculate skill score while filtering obviously bad
        Naukri skill categories such as 'I', 'A', 'Architecture'
        and 'Design'.
        """

        valid_job_skills = cls._valid_job_skills(
            job_skills
        )

        # No meaningful skills available.
        if not valid_job_skills:
            return 0.0, set()

        # Use the existing skill matcher.
        raw_score, matched_skills = calculate_skill_score(
            resume_text,
            ", ".join(sorted(valid_job_skills))
        )

        # Keep only skills that are actually valid.
        matched_skills = {
            skill.lower().strip()
            for skill in matched_skills
            if skill.lower().strip()
            in valid_job_skills
        }

        # Recalculate using cleaned skills.
        score = (
            len(matched_skills)
            / len(valid_job_skills)
        )

        return float(score), matched_skills

    # =========================================================
    # Title matching
    # =========================================================

    @classmethod
    def calculate_title_score(
        cls,
        resume_category,
        job_title
    ):
        """
        Calculate semantic-ish title relevance.

        Generic words are ignored.

        Related domains are given partial relevance, for example:

            AI Engineer
                -> AI Engineer       = strong
                -> Machine Learning  = strong
                -> Data Scientist    = related
                -> Computer Vision   = related
                -> Network Engineer  = weak/no match
        """

        resume_words = cls._tokenize(
            resume_category
        )

        job_words = cls._tokenize(
            job_title
        )

        # Remove generic words.
        resume_specific = (
            resume_words
            - cls.GENERIC_TITLE_WORDS
        )

        job_specific = (
            job_words
            - cls.GENERIC_TITLE_WORDS
        )

        if not resume_specific:
            return 0.0

        # -----------------------------------------------------
        # Direct word matching
        # -----------------------------------------------------

        direct_matches = (
            resume_specific
            & job_specific
        )

        direct_score = (
            len(direct_matches)
            / len(resume_specific)
        )

        # -----------------------------------------------------
        # Related-domain matching
        # -----------------------------------------------------

        related_score = 0.0

        for group_words in cls.TITLE_GROUPS.values():

            resume_group = (
                resume_specific
                & group_words
            )

            job_group = (
                job_specific
                & group_words
            )

            if resume_group and job_group:

                # Strong partial score for related terms.
                related_score = max(
                    related_score,
                    0.75
                )

        # Direct match should take priority.
        score = max(
            direct_score,
            related_score
        )

        return float(
            min(score, 1.0)
        )

    # =========================================================
    # Recommendation
    # =========================================================

    def recommend_jobs(
        self,
        resume_index=0,
        top_n=10
    ):
        """Return top matching jobs."""

        # -----------------------------------------------------
        # Validate inputs
        # -----------------------------------------------------

        if resume_index < 0:
            raise IndexError(
                f"Invalid resume index: {resume_index}"
            )

        if resume_index >= len(self.resumes):
            raise IndexError(
                f"Invalid resume index: {resume_index}"
            )

        if top_n <= 0:
            raise ValueError(
                "top_n must be greater than 0"
            )

        # -----------------------------------------------------
        # Resume information
        # -----------------------------------------------------

        resume_row = self.resumes.iloc[
            resume_index
        ]

        resume_vector = self.resume_matrix[
            resume_index
        ]

        resume_text = str(
            resume_row["text"]
        )

        resume_category = str(
            resume_row["Category"]
        )

        # -----------------------------------------------------
        # TF-IDF similarity
        # -----------------------------------------------------

        similarities = cosine_similarity(
            resume_vector,
            self.job_matrix
        ).flatten()

        # -----------------------------------------------------
        # Calculate hybrid scores
        # -----------------------------------------------------

        results = []

        for index, similarity in enumerate(
            similarities
        ):

            job = self.jobs.iloc[
                index
            ]

            # ---------------------------------------------
            # Skill matching
            # ---------------------------------------------

            skill_score, matched_skills = (
                self._calculate_safe_skill_score(
                    resume_text,
                    job["skills"]
                )
            )

            # ---------------------------------------------
            # Title matching
            # ---------------------------------------------

            title_score = (
                self.calculate_title_score(
                    resume_category,
                    job["title"]
                )
            )

            # ---------------------------------------------
            # Hybrid score
            # ---------------------------------------------
            #
            # 60% TF-IDF
            # 30% Skills
            # 10% Title relevance
            #

            final_score = (
                (0.60 * float(similarity))
                + (0.30 * float(skill_score))
                + (0.10 * float(title_score))
            )

            results.append(
                {
                    "title": job["title"],
                    "company": job["company"],
                    "location": job["location"],
                    "skills": job["skills"],
                    "experience": job["experience"],
                    "source": job["source"],

                    "tfidf_score": float(
                        similarity
                    ),

                    "skill_score": float(
                        skill_score
                    ),

                    "title_score": float(
                        title_score
                    ),

                    "match_score": float(
                        final_score
                    ),

                    "matched_skills": sorted(
                        matched_skills
                    ),
                }
            )

        # -----------------------------------------------------
        # Sort by final score
        # -----------------------------------------------------

        results.sort(
            key=lambda x: x["match_score"],
            reverse=True
        )

        return results[:top_n]
