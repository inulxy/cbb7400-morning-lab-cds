"""Study settings for preprocessing MIMIC-IV into the next-morning CBC analysis table.

Sections: 1 data and cohort, 2 labels, 3 features, 4 split. Item IDs, care-unit
names and keyword lists were checked on MIMIC-IV v3.1 (`tests/test_pipeline.py`
re-checks the item IDs; `data.access.lookup_itemids` lists candidates if a newer
release changes them).
"""

# ============================================================================
# 1. Data and cohort
# ============================================================================
SNAPSHOT_HOUR = 20            # prediction is made at 20:00 the evening before
TARGET_START_OFFSET_H = 8     # 20:00 + 8 h  = 04:00 next morning
TARGET_END_OFFSET_H = 14      # 20:00 + 14 h = 10:00 next morning
HISTORY_HOURS = 72            # a CBC counts as "repeat" if one resulted in the last 72 h
MIN_AGE = 18

# MIMIC-IV hosp.d_labitems. Hematology items only; blood-gas hemoglobin (50811) is a different test.
CBC_ITEMIDS = {"hgb": 51222, "wbc": 51301, "plt": 51265}
CONTEXT_LAB_ITEMIDS = {"bun": 51006, "creat": 50912, "inr": 51237, "ptt": 51275, "albumin": 50862, "rdw": 51277}
COMPONENTS = list(CBC_ITEMIDS)

# Regexes on transfers.careunit. Anything not matched is a general ward.
ICU_PATTERN = r"(?i)(intensive care|\bicu\b|\bccu\b|cvicu|micu|sicu|tsicu)"
ED_PATTERN = r"(?i)emergency"
# Nursery units are newborn care, not adult wards.
EXCLUDED_UNIT_PATTERN = r"(?i)(pacu|unknown|labor|delivery|obstetric|discharge lounge|^observation$|psychiatry|nursery)"

# ============================================================================
# 2. Labels: what "stable" means
# ============================================================================
# Clinician consensus thresholds from SmartAlert (Liang et al., 2025, Supplement S2).
# Stable interval = [last - drop, last + rise], clipped to [low, high] when the last
# value is inside [low, high]; a last value already outside is judged on change alone.
CONSENSUS_THRESHOLDS = {
    "hgb": {"drop": 0.99, "rise": 1.9, "low": 9.5, "high": 16.4},
    "wbc": {"drop": 2.7, "rise": 1.8, "low": 4.6, "high": 11.6},
    "plt": {"drop": 36.5, "rise": 65.6, "low": 124.7, "high": 496.1},
}
# Jiang et al. (AMIA 2023): +/- 25% of the reference-range width, symmetric (sensitivity analysis).
SYMMETRIC_THRESHOLDS = {"hgb": 1.0, "wbc": 1.75, "plt": 62.5}

# Jiang et al.: tests whose last value falls outside these ranges are not predicted.
ACCEPTABLE_PRIOR_RANGE = {"hgb": (7, 25), "wbc": (1, 20), "plt": (50, 1000)}

# Safety outcomes (evaluation only, never model inputs).
CRITICAL_LOW = {"hgb": 7.0, "plt": 50.0}
SAFETY_WINDOW_HOURS = 24      # transfusion / ICU transfer within this long after the next-morning result

# ============================================================================
# 3. Features (all from before the snapshot)
# ============================================================================
MED_LOOKBACK_HOURS = 48
MIN_CATEGORY_ROWS = 100       # rarer service / admission-type values are one-hot encoded as OTHER

# emar.event_txt values that mean the dose was actually given (checked on the demo).
EMAR_GIVEN_PATTERN = r"^(delayed )?administered|^started|^restarted|^confirmed|^applied"

# Drug classes, regex on lower-case emar.medication.
MED_CLASSES = {
    "heparin": r"^heparin( sodium)?$",   # excludes flushes and dwells
    "enoxaparin": r"enoxaparin|lovenox",
    "warfarin": r"warfarin|coumadin",
    "doac": r"apixaban|rivaroxaban|dabigatran|edoxaban",
    "antiplatelet": r"aspirin|clopidogrel|ticagrelor|prasugrel",
    "antibiotic": r"vancomycin|piperacillin|cefepime|ceftriaxone|meropenem|cefazolin|levofloxacin|metronidazole",
    "steroid": r"prednisone|methylprednisolone|dexamethasone|hydrocortisone",
    "gcsf": r"filgrastim|pegfilgrastim",
    "iron_epo": r"ferrous|iron sucrose|epoetin|darbepoetin",
}

# Cytotoxic chemotherapy, regex on lower-case emar.medication. Counts drop to their lowest
# 7-14 days after a dose, so chemotherapy has a longer look-back than the 48 h drug classes.
CHEMO_LOOKBACK_DAYS = 14
CHEMO_PATTERN = (
    r"cyclophosphamide|doxorubicin|daunorubicin|idarubicin|cytarabine|etoposide|cisplatin|"
    r"carboplatin|oxaliplatin|paclitaxel|docetaxel|gemcitabine|fluorouracil|methotrexate|"
    r"vincristine|vinblastine|ifosfamide|bendamustine|azacitidine|decitabine|fludarabine|busulfan|"
    r"melphalan|mitoxantrone|bleomycin|irinotecan|pemetrexed|cladribine|clofarabine|venetoclax|"
    r"hydroxyurea"
)

# Blood products: absent from emar on the demo, recorded as poe orders (order_type 'Blood Bank').
# Subtype 'Blood tests' is type & screen, not a transfusion. Order time is used as event time.
TRANSFUSION_POE_SUBTYPES = ["Red Cell Product Order", "Platelet Product Order"]

# Therapeutic IV heparin, from prescriptions active at the snapshot.
HEPARIN_IV_DRUG_PATTERN = r"heparin"
HEPARIN_IV_EXCLUDE_PATTERN = r"flush|lock|dwell|hemodialysis|crrt|iabp"
HEPARIN_IV_ROUTES = ["IV", "IV DRIP"]

# Care units used by features.
HARD_RULE_LOOKBACK_HOURS = 48                       # look-back for a recent PACU stay
HEME_ONC_UNIT_PATTERN = r"(?i)oncology"             # transfers.careunit: Hematology/Oncology (+ Intermediate), Oncology
RECENT_SURGERY_UNIT_PATTERN = r"(?i)pacu"           # a PACU stay = surgery in the last 48 h

# ============================================================================
# 4. Split
# ============================================================================
RANDOM_SEED = 7400
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)   # train / validation / test, by patient
