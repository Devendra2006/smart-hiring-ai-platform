"""
Read the raw datasets.

Resume and LinkedIn datasets are CSV files.
Naukri dataset is LDJSON (JSON Lines).

Renaming and merging happen in preprocess.py.
"""

import pandas as pd
from src import config


def _clean_columns(df):
    """Remove hidden BOM and whitespace from column names."""
    df.columns = (
        df.columns
        .astype(str)
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
    )
    return df


def _read_csv(path, usecols=None):
    """Read a CSV file safely."""
    try:
        df = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
            on_bad_lines="skip",
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            path,
            usecols=usecols,
            low_memory=False,
            on_bad_lines="skip",
            encoding="latin-1",
        )

    return _clean_columns(df)


def load_resumes():
    """Load resume dataset."""
    return _read_csv(config.RESUME_CSV)

def load_naukri():
    """Load Naukri LDJSON job dataset."""
    df = pd.read_json(
        config.NAUKRI_LDJSON,
        lines=True,
    )

    return _clean_columns(df)


def linkedin_available():
    """Return True if LinkedIn dataset exists."""
    return (
        config.LINKEDIN_POSTINGS_CSV.exists()
        and config.LINKEDIN_JOB_SKILLS_CSV.exists()
        and config.LINKEDIN_SKILLS_MAP_CSV.exists()
    )


def _linkedin_skills_by_job():
    """Create one skills string per job."""

    job_skills = _read_csv(
        config.LINKEDIN_JOB_SKILLS_CSV,
        usecols=["job_id", "skill_abr"],
    )

    skill_map = _read_csv(
        config.LINKEDIN_SKILLS_MAP_CSV,
        usecols=["skill_abr", "skill_name"],
    )

    merged = job_skills.merge(
        skill_map,
        on="skill_abr",
        how="left",
    )

    merged = merged.dropna(
        subset=["skill_name"]
    )

    grouped = (
        merged.groupby("job_id")["skill_name"]
        .apply(lambda x: ", ".join(sorted(set(x))))
        .reset_index()
        .rename(
            columns={"skill_name": "skills"}
        )
    )

    return grouped


def load_linkedin():
    """Load LinkedIn dataset."""

    cols = [
        "job_id",
        "title",
        "company_name",
        "location",
        "description",
        "formatted_experience_level",
    ]

    postings = _read_csv(
        config.LINKEDIN_POSTINGS_CSV,
        usecols=cols,
    )

    skills = _linkedin_skills_by_job()

    postings = postings.merge(
        skills,
        on="job_id",
        how="left",
    )

    return postings


# ---------------------- TEST ----------------------

if __name__ == "__main__":

    print("=" * 60)
    print("SMARTHIRE DATA LOADER")
    print("=" * 60)

    print("\nLoading Resume Dataset...")
    resumes = load_resumes()
    print(resumes.head())
    print("Resume Shape:", resumes.shape)

    print("\nLoading Naukri Dataset...")
    naukri = load_naukri()
    print(naukri.head())
    print("Naukri Shape:", naukri.shape)

    if linkedin_available():
        print("\nLoading LinkedIn Dataset...")
        linkedin = load_linkedin()
        print(linkedin.head())
        print("LinkedIn Shape:", linkedin.shape)
    else:
        print("\nLinkedIn dataset not found.")