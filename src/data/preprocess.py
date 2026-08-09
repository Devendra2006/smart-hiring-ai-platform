
"""Clean and merge SmartHire datasets.

Run:
    python -m src.data.preprocess

Outputs:
    data/interim/job_corpus.csv
    data/processed/jobs_clean.csv
    data/processed/resumes_clean.csv
"""

import ast
import re

import pandas as pd

from src import config
from src.data import load_data


# ----------------------------------------------------------------------------
# Text cleaning
# ----------------------------------------------------------------------------

def clean_text(text):
    """Lowercase text, remove URLs/punctuation, and normalize whitespace."""

    if text is None:
        return ""

    if isinstance(text, float) and pd.isna(text):
        return ""

    # Convert lists/dictionaries/other values to text safely.
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()

    # Remove URLs.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Keep letters, numbers, +, #, dots and spaces.
    text = re.sub(r"[^a-z0-9+#. ]", " ", text)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


def list_to_text(value):
    """Convert dataset list-like values into readable text."""

    if value is None:
        return ""

    if isinstance(value, float) and pd.isna(value):
        return ""

    if isinstance(value, list):
        return " ".join(str(x) for x in value)

    if isinstance(value, tuple):
        return " ".join(str(x) for x in value)

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return ""

        # Some resume fields are stored as strings representing Python lists.
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = ast.literal_eval(value)

                if isinstance(parsed, list):
                    return " ".join(str(x) for x in parsed)

            except (ValueError, SyntaxError):
                pass

        return value

    return str(value)


def combine_resume_fields(row):
    """Build one searchable text field from the available resume columns."""

    fields = [
        "career_objective",
        "skills",
        "educational_institution_name",
        "degree_names",
        "major_field_of_studies",
        "professional_company_names",
        "related_skils_in_job",
        "positions",
        "responsibilities",
        "role_positions",
        "languages",
        "certification_skills",
        "skills_required",
        "educationaL_requirements",
        "experiencere_requirement",
        "responsibilities.1",
    ]

    parts = []

    for column in fields:
        if column in row.index:
            value = list_to_text(row[column])

            if value:
                parts.append(value)

    return clean_text(" ".join(parts))


# ----------------------------------------------------------------------------
# Map Naukri dataset
# ----------------------------------------------------------------------------

def _map_naukri(df):
    """Map the actual Naukri LDJSON fields to the common job schema."""

    rename_map = {
        "job_title": "title",
        "company_name": "company",
        "city": "location",
        "job_description": "description",
    }

    out = df.rename(columns=rename_map).copy()

    # Naukri does not provide the same skills/experience columns
    # expected by the common schema, so create them safely.
    if "skills" not in out.columns:
        out["skills"] = ""

    if "experience" not in out.columns:
        out["experience"] = ""

    # Category can provide useful additional information for matching.
    if "category" in out.columns:
        out["skills"] = (
            out["skills"].fillna("").astype(str)
            + " "
            + out["category"].fillna("").astype(str)
        )

    # job_type can also be useful context.
    if "job_type" in out.columns:
        out["experience"] = (
            out["experience"].fillna("").astype(str)
            + " "
            + out["job_type"].fillna("").astype(str)
        )

    for column in config.COMMON_JOB_COLUMNS:
        if column not in out.columns:
            out[column] = ""

    out["source"] = "naukri"

    return out[
        config.COMMON_JOB_COLUMNS + ["source"]
    ]


# ----------------------------------------------------------------------------
# Map LinkedIn dataset
# ----------------------------------------------------------------------------

def _map_linkedin(df):
    """Map LinkedIn columns to the common job schema."""

    out = df.rename(
        columns={
            "title": "title",
            "company_name": "company",
            "location": "location",
            "skills": "skills",
            "description": "description",
            "formatted_experience_level": "experience",
        }
    ).copy()

    for column in config.COMMON_JOB_COLUMNS:
        if column not in out.columns:
            out[column] = ""

    out["source"] = "linkedin"

    return out[
        config.COMMON_JOB_COLUMNS + ["source"]
    ]


# ----------------------------------------------------------------------------
# Build merged job corpus
# ----------------------------------------------------------------------------

def build_job_corpus():
    """Merge available job datasets and create model-ready job text."""

    print("\n=== Building job corpus ===")

    frames = []

    # Naukri
    print("Loading Naukri dataset...")
    naukri = load_data.load_naukri()

    print(f"Naukri rows loaded: {len(naukri):,}")

    frames.append(_map_naukri(naukri))

    # LinkedIn
    if load_data.linkedin_available():
        print("LinkedIn found -> merging it into the corpus.")

        linkedin = load_data.load_linkedin()

        print(f"LinkedIn rows loaded: {len(linkedin):,}")

        frames.append(_map_linkedin(linkedin))

    else:
        print(
            "LinkedIn not found -> building corpus from Naukri only."
        )

    # Merge sources.
    corpus = pd.concat(
        frames,
        ignore_index=True,
    )

    # Make sure all common columns exist and are strings.
    for column in config.COMMON_JOB_COLUMNS:
        corpus[column] = (
            corpus[column]
            .fillna("")
            .astype(str)
        )

    # Keep rows with either title or description.
    corpus = corpus[
        (corpus["title"].str.strip() != "")
        | (corpus["description"].str.strip() != "")
    ]

    # Remove duplicate postings.
    corpus = corpus.drop_duplicates(
        subset=[
            "title",
            "company",
            "location",
        ]
    )

    corpus = corpus.reset_index(drop=True)

    # Save merged corpus.
    config.INTERIM_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    corpus.to_csv(
        config.JOB_CORPUS_CSV,
        index=False,
    )

    print(
        f"Saved {len(corpus):,} jobs -> "
        f"{config.JOB_CORPUS_CSV}"
    )

    # Build model-ready text.
    processed = corpus.copy()

    processed["text"] = (
        processed["title"]
        + " "
        + processed["skills"]
        + " "
        + processed["description"]
        + " "
        + processed["experience"]
    ).map(clean_text)

    processed = processed[
        processed["text"].str.strip() != ""
    ]

    # Save processed jobs.
    config.PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    processed.to_csv(
        config.JOBS_CLEAN_CSV,
        index=False,
    )

    print(
        f"Saved {len(processed):,} model-ready jobs -> "
        f"{config.JOBS_CLEAN_CSV}"
    )

    return processed


# ----------------------------------------------------------------------------
# Build cleaned resume table
# ----------------------------------------------------------------------------

def build_clean_resumes():
    """Build searchable resume text from the actual resume dataset."""

    print("\n=== Building resume table ===")

    df = load_data.load_resumes()

    print(f"Resume rows loaded: {len(df):,}")

    # The dataset uses a hidden BOM in job_position_name.
    # load_data.py now removes it automatically.
    if "job_position_name" in df.columns:
        df["Category"] = df["job_position_name"].fillna("").map(
            list_to_text
        )
    else:
        df["Category"] = ""

    # Build one combined searchable resume text.
    df["text"] = df.apply(
        combine_resume_fields,
        axis=1,
    )

    # If the combined fields are empty, use Category as fallback.
    empty_mask = df["text"].str.strip() == ""

    df.loc[empty_mask, "text"] = (
        df.loc[empty_mask, "Category"]
        .map(clean_text)
    )

    # Keep only usable records.
    df = df[
        df["text"].str.strip() != ""
    ]

    df = df[
        [
            "Category",
            "text",
        ]
    ]

    # Save processed resumes.
    config.PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        config.RESUMES_CLEAN_CSV,
        index=False,
    )

    print(
        f"Saved {len(df):,} resumes -> "
        f"{config.RESUMES_CLEAN_CSV}"
    )

    print(
        f"Resume categories: "
        f"{df['Category'].replace('', pd.NA).notna().sum():,}"
    )

    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():

    print("=" * 60)
    print("SMARTHIRE PREPROCESSING")
    print("=" * 60)

    build_clean_resumes()

    build_job_corpus()

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()

