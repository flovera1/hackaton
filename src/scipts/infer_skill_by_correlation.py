import pandas as pd
import numpy as np
from pathlib import Path

SKILLS_FILE = "C:/Users/jean.grifnee/hackaton/data/Hackaton - WD Skills.xlsx"
SPECIALIZATION_FILE = "C:/Users/jean.grifnee/hackaton/data/Hackaton - WD Specialization.xlsx"
CERTIFICATION_FILE = "C:/Users/jean.grifnee/hackaton/data/Hackaton - WD Certification.xlsx"

MIN_SUPPORT = 5
MIN_CONFIDENCE = 0.35
MIN_LIFT = 1.2
MIN_SCORE = 0.45

DECLARED_WEIGHT = 1.0
INFERRED_WEIGHT = 0.6

OUTPUT_FILE = "new_skills.xlsx"


def normalize_text(x):
    if pd.isna(x):
        return None
    x = str(x).strip().lower()
    x = " ".join(x.split())
    return x if x else None


def load_data():
    skills = pd.read_excel(SKILLS_FILE, sheet_name="WD_Skills")
    specializations = pd.read_excel(SPECIALIZATION_FILE, sheet_name="WD_Specialization")
    certifications = pd.read_excel(CERTIFICATION_FILE, sheet_name="WD_Certification")

    skills = skills[["Worker ID", "Skills", "Skill Level"]].dropna(subset=["Worker ID", "Skills"])
    specializations = specializations[["Worker ID", "Specialization", "Specialization Level"]].dropna(subset=["Worker ID", "Specialization"])
    certifications = certifications[["Worker ID", "Certification"]].dropna(subset=["Worker ID", "Certification"])

    skills["skill_norm"] = skills["Skills"].apply(normalize_text)
    specializations["specialization_norm"] = specializations["Specialization"].apply(normalize_text)
    certifications["certification_norm"] = certifications["Certification"].apply(normalize_text)

    skills = skills.dropna(subset=["skill_norm"]).drop_duplicates(["Worker ID", "skill_norm"])
    specializations = specializations.dropna(subset=["specialization_norm"]).drop_duplicates(["Worker ID", "specialization_norm"])
    certifications = certifications.dropna(subset=["certification_norm"]).drop_duplicates(["Worker ID", "certification_norm"])

    return skills, specializations, certifications


def compute_associations(left_df, left_col, left_label_col, skills_df):
    total_workers = skills_df["Worker ID"].nunique()

    skill_worker_count = (
        skills_df.groupby("skill_norm")["Worker ID"]
        .nunique()
        .rename("skill_workers")
        .reset_index()
    )

    left_worker_count = (
        left_df.groupby(left_col)["Worker ID"]
        .nunique()
        .rename("left_workers")
        .reset_index()
    )

    pairs = left_df[["Worker ID", left_col, left_label_col]].merge(
        skills_df[["Worker ID", "skill_norm", "Skills"]],
        on="Worker ID",
        how="inner"
    )

    both_count = (
        pairs.groupby([left_col, left_label_col, "skill_norm", "Skills"])["Worker ID"]
        .nunique()
        .rename("both_workers")
        .reset_index()
    )

    assoc = both_count.merge(left_worker_count, on=left_col, how="left")
    assoc = assoc.merge(skill_worker_count, on="skill_norm", how="left")

    assoc["confidence"] = assoc["both_workers"] / assoc["left_workers"]
    assoc["skill_base_rate"] = assoc["skill_workers"] / total_workers
    assoc["lift"] = assoc["confidence"] / assoc["skill_base_rate"]

    assoc["support_ratio"] = assoc["both_workers"] / total_workers

    assoc["association_score"] = (
        0.65 * assoc["confidence"]
        + 0.25 * np.minimum(assoc["lift"] / 3, 1)
        + 0.10 * np.minimum(assoc["both_workers"] / 20, 1)
    )

    assoc = assoc[
        (assoc["both_workers"] >= MIN_SUPPORT)
        & (assoc["confidence"] >= MIN_CONFIDENCE)
        & (assoc["lift"] >= MIN_LIFT)
        & (assoc["association_score"] >= MIN_SCORE)
    ].copy()

    assoc = assoc.sort_values(
        [left_label_col, "association_score", "confidence", "both_workers"],
        ascending=[True, False, False, False]
    )

    return assoc


def infer_skills_from_source(source_df, source_norm_col, source_label_col, assoc_df, source_type):
    inferred = source_df[["Worker ID", source_norm_col, source_label_col]].merge(
        assoc_df[
            [
                source_norm_col,
                source_label_col,
                "skill_norm",
                "Skills",
                "association_score",
                "confidence",
                "lift",
                "both_workers"
            ]
        ],
        on=[source_norm_col, source_label_col],
        how="inner"
    )

    inferred["skill_source"] = f"inferred_from_{source_type}"
    inferred["weight"] = INFERRED_WEIGHT
    inferred["evidence"] = inferred[source_label_col]

    return inferred[
        [
            "Worker ID",
            "Skills",
            "skill_norm",
            "skill_source",
            "weight",
            "evidence",
            "association_score",
            "confidence",
            "lift",
            "both_workers"
        ]
    ]


def build_final_skills(skills, specializations, certifications, spec_assoc, cert_assoc):
    declared = skills[["Worker ID", "Skills", "skill_norm"]].copy()
    declared["skill_source"] = "declared"
    declared["weight"] = DECLARED_WEIGHT
    declared["evidence"] = "declared_by_employee"
    declared["association_score"] = 1.0
    declared["confidence"] = 1.0
    declared["lift"] = np.nan
    declared["both_workers"] = np.nan

    inferred_from_spec = infer_skills_from_source(
        source_df=specializations,
        source_norm_col="specialization_norm",
        source_label_col="Specialization",
        assoc_df=spec_assoc,
        source_type="specialization"
    )

    inferred_from_cert = infer_skills_from_source(
        source_df=certifications,
        source_norm_col="certification_norm",
        source_label_col="Certification",
        assoc_df=cert_assoc,
        source_type="certification"
    )

    all_skills = pd.concat(
        [declared, inferred_from_spec, inferred_from_cert],
        ignore_index=True
    )

    source_priority = {
        "declared": 3,
        "inferred_from_certification": 2,
        "inferred_from_specialization": 1
    }

    all_skills["source_priority"] = all_skills["skill_source"].map(source_priority).fillna(0)

    all_skills = all_skills.sort_values(
        ["Worker ID", "skill_norm", "source_priority", "association_score", "confidence"],
        ascending=[True, True, False, False, False]
    )

    final_unique = all_skills.drop_duplicates(
        subset=["Worker ID", "skill_norm"],
        keep="first"
    ).copy()

    evidence_summary = (
        all_skills.groupby(["Worker ID", "skill_norm"])
        .agg(
            all_sources=("skill_source", lambda x: " | ".join(sorted(set(x)))),
            all_evidence=("evidence", lambda x: " | ".join(sorted(set(map(str, x)))))
        )
        .reset_index()
    )

    final_unique = final_unique.merge(
        evidence_summary,
        on=["Worker ID", "skill_norm"],
        how="left"
    )

    def classify_origin(all_sources):
        sources = set(str(all_sources).split(" | "))

        has_declared = "declared" in sources
        has_cert = "inferred_from_certification" in sources
        has_spec = "inferred_from_specialization" in sources

        if has_declared and (has_cert or has_spec):
            return "declared_and_inferred"
        elif has_declared:
            return "declared"
        elif has_cert and has_spec:
            return "inferred_certification_and_specialization"
        elif has_cert:
            return "inferred_from_certification"
        elif has_spec:
            return "inferred_from_specialization"
        else:
            return "unknown"

    final_unique["skill_origin"] = final_unique["all_sources"].apply(classify_origin)

    final_unique["confidence_level"] = np.where(
        final_unique["skill_origin"].isin(["declared", "declared_and_inferred"]),
        1.0,
        final_unique["association_score"]
    )

    final_unique = final_unique[
        [
            "Worker ID",
            "Skills",
            "skill_norm",
            "skill_origin",
            "skill_source",
            "weight",
            "evidence",
            "all_sources",
            "all_evidence",
            "association_score",
            "confidence",
            "confidence_level",
            "lift",
            "both_workers"
        ]
    ]

    return final_unique, all_skills


def make_linkedin_reference_tables(spec_assoc, cert_assoc):
    specialization_to_skills = (
        spec_assoc.groupby(["Specialization", "specialization_norm"])
        .apply(
            lambda x: sorted(
                set(x.sort_values("association_score", ascending=False)["Skills"])
            )
        )
        .reset_index(name="associated_skills")
    )

    certification_to_skills = (
        cert_assoc.groupby(["Certification", "certification_norm"])
        .apply(
            lambda x: sorted(
                set(x.sort_values("association_score", ascending=False)["Skills"])
            )
        )
        .reset_index(name="associated_skills")
    )

    specialization_to_skills["associated_skills_text"] = specialization_to_skills["associated_skills"].apply(
        lambda x: ", ".join(x)
    )

    certification_to_skills["associated_skills_text"] = certification_to_skills["associated_skills"].apply(
        lambda x: ", ".join(x)
    )

    return specialization_to_skills, certification_to_skills


def main():
    skills, specializations, certifications = load_data()

    spec_assoc = compute_associations(
        left_df=specializations,
        left_col="specialization_norm",
        left_label_col="Specialization",
        skills_df=skills
    )

    cert_assoc = compute_associations(
        left_df=certifications,
        left_col="certification_norm",
        left_label_col="Certification",
        skills_df=skills
    )

    final_unique_skills, all_skill_evidence = build_final_skills(
        skills=skills,
        specializations=specializations,
        certifications=certifications,
        spec_assoc=spec_assoc,
        cert_assoc=cert_assoc
    )

    specialization_to_skills, certification_to_skills = make_linkedin_reference_tables(
        spec_assoc=spec_assoc,
        cert_assoc=cert_assoc
    )

    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        final_unique_skills.to_excel(writer, sheet_name="new_skills", index=False)
        all_skill_evidence.to_excel(writer, sheet_name="all_skill_evidence", index=False)
        spec_assoc.to_excel(writer, sheet_name="specialization_skill_assoc", index=False)
        cert_assoc.to_excel(writer, sheet_name="certification_skill_assoc", index=False)
        specialization_to_skills.to_excel(writer, sheet_name="specialization_to_skills", index=False)
        certification_to_skills.to_excel(writer, sheet_name="certification_to_skills", index=False)

    print(f"Done. Output saved to {OUTPUT_FILE}")
    print(f"Original declared skills: {len(skills)}")
    print(f"Final unique worker-skills: {len(final_unique_skills)}")
    print(f"Inferred or declared skill rows before deduplication: {len(all_skill_evidence)}")
    print(f"Specialization-skill associations kept: {len(spec_assoc)}")
    print(f"Certification-skill associations kept: {len(cert_assoc)}")


if __name__ == "__main__":
    main()