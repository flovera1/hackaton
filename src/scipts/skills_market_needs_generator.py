import pandas as pd
import numpy as np
import re
from pathlib import Path


LINKEDIN_FILE = "new_outputs/test.csv"
INTERNAL_FILE = "new_skills.xlsx"
OUTPUT_FILE = "market_skill_demand.xlsx"

MIN_ASSOC_SCORE = 0.45

EXPLICIT_SKILL_WEIGHT = 1.0
INFERRED_SKILL_WEIGHT = 0.6


def normalize_text(x):
    if pd.isna(x):
        return ""

    x = str(x).lower()
    x = re.sub(r"<[^>]+>", " ", x)
    x = re.sub(r"[^a-z0-9+#./\- ]", " ", x)
    x = " ".join(x.split())

    return x


def clean_job_url(x):
    if pd.isna(x):
        return ""

    x = str(x)

    match = re.search(r'https?://[^"\s<>]+', x)
    if match:
        x = match.group(0)

    x = x.strip()
    x = x.split("?")[0]

    return x


def contains_term(text, term):
    term = normalize_text(term)

    if not term:
        return False

    pattern = r"(?<![a-zA-Z0-9])" + re.escape(term) + r"(?![a-zA-Z0-9])"

    return re.search(pattern, text) is not None


def deduplicate_jobs(jobs):
    jobs = jobs.copy()

    jobs["clean_job_url"] = jobs["job_url_hyper"].apply(clean_job_url)

    before = len(jobs)

    jobs = jobs.drop_duplicates(
        subset=["clean_job_url"],
        keep="first"
    )

    jobs["description_norm"] = jobs["description"].apply(normalize_text)
    jobs["title_norm"] = jobs["title"].apply(normalize_text)
    jobs["company_norm"] = jobs["company"].apply(normalize_text)
    jobs["location_norm"] = jobs["location"].apply(normalize_text)

    jobs = jobs.drop_duplicates(
        subset=["title_norm", "company_norm", "location_norm", "description_norm"],
        keep="first"
    )

    after = len(jobs)

    print(f"Jobs before deduplication: {before}")
    print(f"Jobs after deduplication: {after}")
    print(f"Duplicate jobs removed: {before - after}")

    return jobs


def load_inputs():
    jobs = pd.read_csv(LINKEDIN_FILE)
    jobs = deduplicate_jobs(jobs)

    skills = pd.read_excel(INTERNAL_FILE, sheet_name="new_skills")
    spec_assoc = pd.read_excel(INTERNAL_FILE, sheet_name="specialization_skill_assoc")
    cert_assoc = pd.read_excel(INTERNAL_FILE, sheet_name="certification_skill_assoc")

    skills_vocab = (
        skills[["Skills", "skill_norm"]]
        .dropna()
        .drop_duplicates("skill_norm")
        .copy()
    )

    spec_assoc = spec_assoc[spec_assoc["association_score"] >= MIN_ASSOC_SCORE].copy()
    cert_assoc = cert_assoc[cert_assoc["association_score"] >= MIN_ASSOC_SCORE].copy()

    return jobs, skills_vocab, spec_assoc, cert_assoc


def extract_explicit_skills(job_text, skills_vocab):
    rows = []

    for _, row in skills_vocab.iterrows():
        skill = row["Skills"]
        skill_norm = row["skill_norm"]

        if contains_term(job_text, skill_norm):
            rows.append(
                {
                    "Skills": skill,
                    "skill_norm": skill_norm,
                    "demand_source": "explicit_skill_match",
                    "demand_weight": EXPLICIT_SKILL_WEIGHT,
                    "matched_entity": skill,
                    "association_score": 1.0
                }
            )

    return rows


def extract_inferred_from_specializations(job_text, spec_assoc):
    rows = []

    for _, row in spec_assoc.iterrows():
        specialization = row["Specialization"]
        specialization_norm = row["specialization_norm"]

        if contains_term(job_text, specialization_norm):
            rows.append(
                {
                    "Skills": row["Skills"],
                    "skill_norm": row["skill_norm"],
                    "demand_source": "inferred_from_specialization",
                    "demand_weight": INFERRED_SKILL_WEIGHT,
                    "matched_entity": specialization,
                    "association_score": row["association_score"]
                }
            )

    return rows


def extract_inferred_from_certifications(job_text, cert_assoc):
    rows = []

    for _, row in cert_assoc.iterrows():
        certification = row["Certification"]
        certification_norm = row["certification_norm"]

        if contains_term(job_text, certification_norm):
            rows.append(
                {
                    "Skills": row["Skills"],
                    "skill_norm": row["skill_norm"],
                    "demand_source": "inferred_from_certification",
                    "demand_weight": INFERRED_SKILL_WEIGHT,
                    "matched_entity": certification,
                    "association_score": row["association_score"]
                }
            )

    return rows


def build_job_skill_mapping(jobs, skills_vocab, spec_assoc, cert_assoc):
    all_rows = []

    for job_idx, job in jobs.iterrows():
        title = job.get("title", "")
        description = job.get("description", "")
        searched_role = job.get("searched_role", "")
        searched_location = job.get("searched_location", "")
        company = job.get("company", "")
        location = job.get("location", "")
        job_type = job.get("job_type", "")
        date_posted = job.get("date_posted", "")
        job_url = job.get("clean_job_url", job.get("job_url_hyper", ""))

        job_text = normalize_text(
            f"{title} {searched_role} {description}"
        )

        extracted = []
        extracted += extract_explicit_skills(job_text, skills_vocab)
        extracted += extract_inferred_from_specializations(job_text, spec_assoc)
        extracted += extract_inferred_from_certifications(job_text, cert_assoc)

        if not extracted:
            continue

        extracted_df = pd.DataFrame(extracted)

        source_priority = {
            "explicit_skill_match": 3,
            "inferred_from_certification": 2,
            "inferred_from_specialization": 1
        }

        extracted_df["source_priority"] = extracted_df["demand_source"].map(source_priority).fillna(0)

        extracted_df = extracted_df.sort_values(
            ["skill_norm", "source_priority", "association_score"],
            ascending=[True, False, False]
        )

        extracted_df = extracted_df.drop_duplicates(
            subset=["skill_norm"],
            keep="first"
        )

        extracted_df["job_id"] = job_idx
        extracted_df["title"] = title
        extracted_df["searched_role"] = searched_role
        extracted_df["searched_location"] = searched_location
        extracted_df["company"] = company
        extracted_df["location"] = location
        extracted_df["job_type"] = job_type
        extracted_df["date_posted"] = date_posted
        extracted_df["job_url"] = job_url

        all_rows.append(extracted_df)

    if not all_rows:
        return pd.DataFrame()

    job_skills = pd.concat(all_rows, ignore_index=True)

    job_skills = job_skills[
        [
            "job_id",
            "job_url",
            "title",
            "company",
            "location",
            "job_type",
            "date_posted",
            "searched_role",
            "searched_location",
            "Skills",
            "skill_norm",
            "demand_source",
            "demand_weight",
            "matched_entity",
            "association_score"
        ]
    ]

    return job_skills


def aggregate_market_demand(job_skills, jobs):
    total_jobs = len(jobs)

    agg = (
        job_skills.groupby(["skill_norm", "Skills"])
        .agg(
            jobs_demanding_skill=("job_id", "nunique"),
            avg_demand_weight=("demand_weight", "mean"),
            avg_association_score=("association_score", "mean"),
            sources=("demand_source", lambda x: " | ".join(sorted(set(x)))),
            matched_entities=("matched_entity", lambda x: " | ".join(sorted(set(map(str, x)))))
        )
        .reset_index()
    )

    agg["total_jobs"] = total_jobs
    agg["market_demand_pct"] = agg["jobs_demanding_skill"] / total_jobs
    agg["weighted_market_demand"] = agg["market_demand_pct"] * agg["avg_demand_weight"]

    agg = agg.sort_values(
        ["market_demand_pct", "jobs_demanding_skill"],
        ascending=False
    )

    return agg


def aggregate_by_role(job_skills, jobs):
    role_total_jobs = (
        jobs[["searched_role"]]
        .reset_index()
        .rename(columns={"index": "job_id"})
        .drop_duplicates(["searched_role", "job_id"])
        .groupby("searched_role")["job_id"]
        .nunique()
        .rename("total_jobs_for_role")
        .reset_index()
    )

    role_agg = (
        job_skills.groupby(["searched_role", "skill_norm", "Skills"])
        .agg(
            jobs_demanding_skill=("job_id", "nunique"),
            avg_demand_weight=("demand_weight", "mean"),
            avg_association_score=("association_score", "mean"),
            sources=("demand_source", lambda x: " | ".join(sorted(set(x)))),
            matched_entities=("matched_entity", lambda x: " | ".join(sorted(set(map(str, x)))))
        )
        .reset_index()
    )

    role_agg = role_agg.merge(
        role_total_jobs,
        on="searched_role",
        how="left"
    )

    role_agg["market_demand_pct_for_role"] = (
        role_agg["jobs_demanding_skill"] / role_agg["total_jobs_for_role"]
    )

    role_agg["weighted_market_demand_for_role"] = (
        role_agg["market_demand_pct_for_role"] * role_agg["avg_demand_weight"]
    )

    role_agg = role_agg.sort_values(
        ["searched_role", "market_demand_pct_for_role", "jobs_demanding_skill"],
        ascending=[True, False, False]
    )

    return role_agg


def build_job_summary(job_skills, jobs):
    summary = (
        job_skills.groupby(
            [
                "job_id",
                "job_url",
                "title",
                "company",
                "location",
                "searched_role",
                "searched_location"
            ]
        )
        .agg(
            detected_skill_count=("skill_norm", "nunique"),
            explicit_skill_count=("demand_source", lambda x: (x == "explicit_skill_match").sum()),
            inferred_skill_count=("demand_source", lambda x: (x != "explicit_skill_match").sum()),
            detected_skills=("Skills", lambda x: ", ".join(sorted(set(map(str, x)))))
        )
        .reset_index()
    )

    return summary.sort_values("detected_skill_count", ascending=False)


def main():
    jobs, skills_vocab, spec_assoc, cert_assoc = load_inputs()

    job_skills = build_job_skill_mapping(
        jobs=jobs,
        skills_vocab=skills_vocab,
        spec_assoc=spec_assoc,
        cert_assoc=cert_assoc
    )

    if job_skills.empty:
        print("No skills were matched in LinkedIn job descriptions.")
        return

    market_demand = aggregate_market_demand(job_skills, jobs)
    role_market_demand = aggregate_by_role(job_skills, jobs)
    job_summary = build_job_summary(job_skills, jobs)

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        job_skills.to_excel(writer, sheet_name="job_skills", index=False)
        market_demand.to_excel(writer, sheet_name="market_skill_demand", index=False)
        role_market_demand.to_excel(writer, sheet_name="role_skill_demand", index=False)
        job_summary.to_excel(writer, sheet_name="job_summary", index=False)

    print(f"Done. Output saved to {OUTPUT_FILE}")
    print(f"Total unique LinkedIn jobs: {len(jobs)}")
    print(f"Jobs with at least one matched skill: {job_skills['job_id'].nunique()}")
    print(f"Unique demanded skills: {job_skills['skill_norm'].nunique()}")
    print(f"Total job-skill rows: {len(job_skills)}")


if __name__ == "__main__":
    main()