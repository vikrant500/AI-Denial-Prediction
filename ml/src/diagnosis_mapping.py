"""Maps Sri Lankan diagnosis text in Dataset5 to ICD-9-CM codes used in Dataset4 (CMS).

ICD-9 codes are stored in CMS data without decimals (e.g., 401.9 -> "4019").
Each diagnosis maps to one or more representative codes; aggregates from CMS
are averaged across all matched codes. An empty list means no ICD-9 equivalent
(e.g., COVID-19 didn't exist in 2008-2010 ICD-9).
"""

DIAGNOSIS_TO_ICD9: dict[str, list[str]] = {
    "Hypertension":      ["4019", "4011", "4010"],     # essential hypertension
    "Diabetes Mellitus": ["25000", "25001", "25002"],  # DM type II
    "Asthma":            ["49390", "49391", "49300"],
    "Migraine":          ["3469", "34690", "34610"],
    "Allergic Reaction": ["9953", "6929", "4779"],
    "Chest Infection":   ["486", "4660", "4659", "4870", "4658"],  # pneumonia + acute resp
    "Gastritis":         ["5350", "5355", "5359"],
    "Fracture":          ["8208", "8128", "8054", "82000", "82021", "8070"],
    "Dengue Fever":      ["0619"],     # rare in US Medicare; may yield NaN
    "COVID-19":          [],           # no ICD-9 equivalent
}
