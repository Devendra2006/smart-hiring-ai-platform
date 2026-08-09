"""Skill extraction and matching for SmartHire."""

import re


IGNORED_SKILLS = {
    "i",
    "ii",
    "iii",
    "iv",
    "v",
    "vi",
    "vii",
    "viii",
    "ix",
    "x",

    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",

    "design",
    "architecture",
    "management",
    "consulting",
    "operations",
    "support",
    "testing",
    "development",
    "programming",
    "software",
    "hardware",
    "engineering",
    "technical",
    "administration",
    "sales",
    "marketing",
    "finance",
    "accounting",
    "human resources",
    "hr",
}


# ---------------------------------------------------------
# Useful technical skills
# ---------------------------------------------------------

KNOWN_SKILLS = {
    "python",
    "java",
    "javascript",
    "typescript",
    "c++",
    "c#",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "oracle",

    "machine learning",
    "deep learning",
    "artificial intelligence",
    "ai",
    "ml",

    "tensorflow",
    "pytorch",
    "keras",
    "scikit learn",
    "sklearn",

    "nlp",
    "natural language processing",
    "computer vision",
    "opencv",

    "pandas",
    "numpy",
    "matplotlib",
    "power bi",
    "tableau",

    "spark",
    "hadoop",
    "hive",

    "aws",
    "azure",
    "gcp",
    "docker",
    "kubernetes",

    "react",
    "react.js",
    "node.js",
    "express",
    "django",
    "flask",

    "git",
    "github",

    "rest api",
    "api",
    "fastapi",

    "data science",
    "data analytics",
    "data analysis",

    "chatbot",
    "llm",
    "generative ai",
    "gen ai",
    "transformers",
    "bert",
    "gpt",
}


# ---------------------------------------------------------
# Normalization
# ---------------------------------------------------------

def normalize_skill(skill):
    """Normalize a skill string."""

    skill = str(skill).lower().strip()

    skill = re.sub(
        r"[^a-z0-9+#.\- ]+",
        " ",
        skill
    )

    skill = re.sub(
        r"\s+",
        " ",
        skill
    )

    return skill.strip()


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

def is_valid_skill(skill):
    """Return True when a skill is meaningful."""

    skill = normalize_skill(skill)

    if not skill:
        return False

    if skill in IGNORED_SKILLS:
        return False

    if len(skill) == 1 and skill.isalpha():
        return False

    if len(skill) < 2:
        return False

    return True


# ---------------------------------------------------------
# Extract explicit skills from job skills field
# ---------------------------------------------------------

def extract_job_skills(job_skills):
    """Extract meaningful skills from the skills column."""

    if job_skills is None:
        return set()

    text = str(job_skills).strip()

    if not text:
        return set()

    parts = re.split(
        r"[,;|]+",
        text
    )

    skills = set()

    for part in parts:

        skill = normalize_skill(part)

        if is_valid_skill(skill):
            skills.add(skill)

    return skills


# ---------------------------------------------------------
# Extract known technical skills from text
# ---------------------------------------------------------

def extract_known_skills(text):
    """Find known technical skills inside arbitrary text."""

    if text is None:
        return set()

    text = normalize_skill(text)

    found = set()

    # Longest skills first so that
    # 'machine learning' is checked before 'learning'.
    ordered_skills = sorted(
        KNOWN_SKILLS,
        key=len,
        reverse=True
    )

    for skill in ordered_skills:

        normalized = normalize_skill(
            skill
        )

        pattern = (
            r"(?<!\w)"
            + re.escape(normalized)
            + r"(?!\w)"
        )

        if re.search(
            pattern,
            text
        ):
            found.add(
                normalized
            )

    return found


# ---------------------------------------------------------
# Resume / job matching
# ---------------------------------------------------------

def find_matching_skills(
    resume_text,
    job_text
):
    """Find technical skills shared by resume and job."""

    resume_skills = extract_known_skills(
        resume_text
    )

    job_skills = extract_known_skills(
        job_text
    )

    return (
        resume_skills
        & job_skills
    )


# ---------------------------------------------------------
# Skill score
# ---------------------------------------------------------

def calculate_skill_score(
    resume_text,
    job_text
):
    """Calculate technical skill overlap."""

    resume_skills = extract_known_skills(
        resume_text
    )

    job_skills = extract_known_skills(
        job_text
    )

    if not resume_skills:
        return 0.0, set()

    if not job_skills:
        return 0.0, set()

    matched_skills = (
        resume_skills
        & job_skills
    )

    score = (
        len(matched_skills)
        / len(resume_skills)
    )

    return float(score), matched_skills