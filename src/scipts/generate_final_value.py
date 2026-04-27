import pandas as pd
import numpy as np

INTERNAL_FILE = "new_skills.xlsx"
MARKET_FILE = "market_skill_demand.xlsx"
OUTPUT_FILE = "final_skill_gap_tableau.xlsx"

# Ajuste cette liste selon tes données
GENERIC_SKILLS = {
    "agile",
    "scrum",
    "communication",
    "leadership",
    "teamwork",
    "problem solving",
    "analytical skills",
    "project management",
    "stakeholder management",
    "english",
    "french",
    "dutch",
    "microsoft office",
    "excel",
    "powerpoint",
    "word",
    "management",
    "consulting",
    "reporting",
    "documentation",
    "collaboration",
    "autonomous",
    "proactive",
    "result oriented",
    "presentation skills"
}

GENERIC_WEIGHT = 0.30
TECHNICAL_WEIGHT = 1.00


def normalize_text(x):
    if pd.isna(x):
        return ""
    return " ".join(str(x).lower().strip().split())


def classify_skill_type(skill_norm):
    skill_norm = normalize_text(skill_norm)

    generic_keywords = [
        "agile",
        "scrum",
        "kanban",
        "communication",
        "leadership",
        "stakeholder",
        "teamwork",
        "problem solving",
        "management",
        "reporting",
        "consulting",
        "presentation",
        "office",
        "excel",
        "powerpoint"
    ]

    for kw in generic_keywords:
        if kw in skill_norm:
            return "generic"

    return "technical"


def get_strategic_weight(skill_type):
    if skill_type == "generic":
        return GENERIC_WEIGHT
    return TECHNICAL_WEIGHT


def main():
    internal = pd.read_excel(INTERNAL_FILE, sheet_name="new_skills")
    market = pd.read_excel(MARKET_FILE, sheet_name="market_skill_demand")

    internal["skill_norm"] = internal["skill_norm"].apply(normalize_text)
    market["skill_norm"] = market["skill_norm"].apply(normalize_text)

    # -----------------------------
    # 1. INTERNAL SUPPLY
    # -----------------------------
    internal_supply = (
        internal.groupby(["skill_norm", "Skills"])
        .agg(
            workers_with_skill=("Worker ID", "nunique"),
            declared_workers=(
                "skill_origin",
                lambda x: x.isin(["declared", "declared_and_inferred"]).sum()
            ),
            inferred_workers=(
                "skill_origin",
                lambda x: x.astype(str).str.contains("inferred").sum()
            ),
            avg_confidence=("confidence_level", "mean"),
            origins=("skill_origin", lambda x: " | ".join(sorted(set(map(str, x)))))
        )
        .reset_index()
    )

    internal_total_skill_mentions = internal_supply["workers_with_skill"].sum()
    total_workers = internal["Worker ID"].nunique()

    internal_supply["total_workers"] = total_workers
    internal_supply["internal_coverage_pct"] = (
        internal_supply["workers_with_skill"] / total_workers
    )

    internal_supply["internal_share"] = (
        internal_supply["workers_with_skill"] / internal_total_skill_mentions
    )

    # -----------------------------
    # 2. MARKET DEMAND
    # -----------------------------
    market_simple = market[
        [
            "skill_norm",
            "Skills",
            "jobs_demanding_skill",
            "market_demand_pct",
            "weighted_market_demand",
            "sources",
            "matched_entities"
        ]
    ].copy()

    market_simple = market_simple.rename(
        columns={
            "jobs_demanding_skill": "market_jobs_demanding_skill"
        }
    )

    market_total_skill_mentions = market_simple["market_jobs_demanding_skill"].sum()

    market_simple["market_share"] = (
        market_simple["market_jobs_demanding_skill"] / market_total_skill_mentions
    )

    # -----------------------------
    # 3. MERGE MARKET + INTERNAL
    # -----------------------------
    final = market_simple.merge(
        internal_supply,
        on=["skill_norm", "Skills"],
        how="outer"
    )

    numeric_cols = [
        "market_jobs_demanding_skill",
        "market_demand_pct",
        "weighted_market_demand",
        "market_share",
        "workers_with_skill",
        "declared_workers",
        "inferred_workers",
        "avg_confidence",
        "total_workers",
        "internal_coverage_pct",
        "internal_share"
    ]

    for col in numeric_cols:
        if col in final.columns:
            final[col] = final[col].fillna(0)

    text_cols = ["sources", "matched_entities", "origins"]
    for col in text_cols:
        if col in final.columns:
            final[col] = final[col].fillna("")

    # -----------------------------
    # 4. GAP SCORES
    # -----------------------------
    final["skill_type"] = final["skill_norm"].apply(classify_skill_type)
    final["strategic_weight"] = final["skill_type"].apply(get_strategic_weight)

    # Raw gap based on normalized distribution
    final["gap_share"] = final["market_share"] - final["internal_share"]

    # Positive gap only = shortage
    final["shortage_score"] = final["gap_share"].clip(lower=0)

    # Penalized score for generic skills
    final["strategic_gap_score"] = (
        final["shortage_score"] * final["strategic_weight"]
    )

    # Extra priority: skill must be both demanded and undercovered
    final["priority_score"] = (
        0.70 * final["strategic_gap_score"]
        + 0.30 * final["market_share"] * final["strategic_weight"]
    )

    # -----------------------------
    # 5. CATEGORIES
    # -----------------------------

    final["gap_category"] = "Balanced"

    # On catégorise seulement les vrais gaps positifs
    positive_idx = final[
        (final["priority_score"] > 0)
        & (final["shortage_score"] > 0)
        & (final["skill_type"] == "technical")
    ].sort_values(
        "priority_score",
        ascending=False
    ).index.tolist()

    n = len(positive_idx)

    # Pyramide plus naturelle :
    # peu de Critical, plus de Moderate, encore plus de Small
    critical_n = min(5, n)
    moderate_n = min(15, max(0, n - critical_n))
    small_n = min(30, max(0, n - critical_n - moderate_n))

    critical_idx = positive_idx[:critical_n]
    moderate_idx = positive_idx[critical_n:critical_n + moderate_n]
    small_idx = positive_idx[critical_n + moderate_n:critical_n + moderate_n + small_n]

    final.loc[critical_idx, "gap_category"] = "Critical gap"
    final.loc[moderate_idx, "gap_category"] = "Moderate gap"
    final.loc[small_idx, "gap_category"] = "Small gap"

    # Skills où l'entreprise est relativement plus forte que le marché
    final.loc[
        (final["gap_share"] < 0)
        & (final["skill_type"] == "technical"),
        "gap_category"
    ] = "Internal strength"

    # Generic skills séparés pour éviter qu'Agile/Scrum polluent le ranking
    final.loc[
        final["skill_type"] == "generic",
        "gap_category"
    ] = "Generic / deprioritized"

    final["business_recommendation"] = np.select(
        [
            final["gap_category"].eq("Critical gap"),
            final["gap_category"].eq("Moderate gap"),
            final["gap_category"].eq("Small gap"),
            final["gap_category"].eq("Internal strength"),
            final["gap_category"].eq("Generic / deprioritized"),
        ],
        [
            "Priority 1 - urgent upskilling or hiring need",
            "Priority 2 - targeted upskilling opportunity",
            "Priority 3 - monitor and develop gradually",
            "Internal strength - potential talent pool",
            "Generic skill - deprioritized in strategic ranking",
        ],
        default="Balanced or low priority"
    )
    

    # -----------------------------
    # 6. CLEAN COLUMN ORDER
    # -----------------------------
    final = final[
        [
            "Skills",
            "skill_norm",
            "skill_type",
            "market_jobs_demanding_skill",
            "market_demand_pct",
            "market_share",
            "workers_with_skill",
            "declared_workers",
            "inferred_workers",
            "internal_coverage_pct",
            "internal_share",
            "gap_share",
            "shortage_score",
            "strategic_weight",
            "strategic_gap_score",
            "priority_score",
            "gap_category",
            "business_recommendation",
            "sources",
            "matched_entities",
            "origins",
            "avg_confidence",
            "total_workers"
        ]
    ]

    final = final.sort_values(
        ["priority_score", "strategic_gap_score", "market_share"],
        ascending=False
    )

    # -----------------------------
    # 7. USEFUL TABLEAU SUBSETS
    # -----------------------------
    top_market_skills = final.sort_values(
        "market_share",
        ascending=False
    ).head(50)

    top_strategic_gaps = final[
        final["skill_type"] == "technical"
    ].sort_values(
        "priority_score",
        ascending=False
    ).head(50)

    generic_skills = final[
        final["skill_type"] == "generic"
    ].sort_values(
        "market_share",
        ascending=False
    )

    # -----------------------------
    # 8. EXPORT
    # -----------------------------
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        final.to_excel(writer, sheet_name="tableau_skill_gap", index=False)
        top_market_skills.to_excel(writer, sheet_name="top_market_skills", index=False)
        top_strategic_gaps.to_excel(writer, sheet_name="top_strategic_gaps", index=False)
        generic_skills.to_excel(writer, sheet_name="generic_skills", index=False)

    print(f"Done. Output saved to {OUTPUT_FILE}")
    print(f"Total skills analyzed: {len(final)}")
    print(f"Technical skills: {(final['skill_type'] == 'technical').sum()}")
    print(f"Generic skills: {(final['skill_type'] == 'generic').sum()}")
    print(f"Critical gaps: {(final['gap_category'] == 'Critical gap').sum()}")
    print(f"Moderate gaps: {(final['gap_category'] == 'Moderate gap').sum()}")


if __name__ == "__main__":
    main()