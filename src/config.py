"""Paths and constants. Import from here instead of hard-coding filenames."""

from pathlib import Path

# -----------------------------
# Project folders
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

# -----------------------------
# Resume Dataset
# -----------------------------
RESUME_CSV = RAW_DIR / "resumes" / "resume_data.csv"

# -----------------------------
# Naukri Dataset
# -----------------------------
NAUKRI_LDJSON = (
    RAW_DIR
    / "jobs"
    / "marketing_sample_for_naukri_com-jobs_listing__20200101_20200331__30k_data.ldjson"
)
# -----------------------------
# LinkedIn Dataset
# -----------------------------
LINKEDIN_DIR = RAW_DIR / "linkedin"

LINKEDIN_POSTINGS_CSV = LINKEDIN_DIR / "postings.csv"

LINKEDIN_JOB_SKILLS_CSV = (
    LINKEDIN_DIR
    / "jobs"
    / "job_skills.csv"
)

LINKEDIN_SKILLS_MAP_CSV = (
    LINKEDIN_DIR
    / "mappings"
    / "skills.csv"
)

# -----------------------------
# Output files
# -----------------------------
JOB_CORPUS_CSV = INTERIM_DIR / "job_corpus.csv"

RESUMES_CLEAN_CSV = PROCESSED_DIR / "resumes_clean.csv"

JOBS_CLEAN_CSV = PROCESSED_DIR / "jobs_clean.csv"

# -----------------------------
# Common Job Schema
# -----------------------------
COMMON_JOB_COLUMNS = [
    "title",
    "company",
    "location",
    "skills",
    "description",
    "experience",
]

# -----------------------------
# Constants
# -----------------------------
RANDOM_STATE = 42
TOP_N = 5