"""Write a small fake MIMIC-IV hosp folder with the columns the pipeline reads.

The data are random and clinically meaningless; they only exist so the
pipeline can be run end to end without credentialed access.

    python tests/make_synthetic_mimic.py --out /tmp/fake_mimic --patients 600
"""

import argparse
from datetime import timedelta as td
from pathlib import Path

import numpy as np
import pandas as pd

ITEMS = {  # itemid: (label, fluid, category, start mean, step sd, low clip, high clip)
    51222: ("Hemoglobin", "Blood", "Hematology", 11.0, 0.45, 5, 18),
    51301: ("White Blood Cells", "Blood", "Hematology", 8.0, 0.8, 0.5, 40),
    51265: ("Platelet Count", "Blood", "Hematology", 230, 18, 10, 900),
    51006: ("Urea Nitrogen", "Blood", "Chemistry", 18, 3, 3, 120),
    50912: ("Creatinine", "Blood", "Chemistry", 1.0, 0.1, 0.3, 8),
    51237: ("INR(PT)", "Blood", "Hematology", 1.1, 0.1, 0.8, 5),
    51275: ("PTT", "Blood", "Hematology", 30, 3, 20, 120),
    50862: ("Albumin", "Blood", "Chemistry", 3.5, 0.2, 1.5, 5),
    51277: ("RDW", "Blood", "Hematology", 14, 0.4, 11, 25),
    50811: ("Hemoglobin", "Blood", "Blood Gas", 11.0, 0.5, 5, 18),
}
CBC = [51222, 51301, 51265, 51277]
CHEM = [51006, 50912, 50862]
COAG = [51237, 51275]
WARDS = ["Medicine", "Med/Surg", "Surgery", "Medicine/Cardiology", "Hematology/Oncology"]
ICU = "Medical Intensive Care Unit (MICU)"
YEAR_GROUPS = ["2008 - 2010", "2011 - 2013", "2014 - 2016", "2017 - 2019", "2020 - 2022"]


def make(out: Path, n_patients: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in ["patients", "admissions", "transfers", "services", "labevents",
                            "emar", "prescriptions", "poe"]}
    lab_id = specimen = emar_id = poe_n = transfer_id = 0
    base = pd.Timestamp("2150-01-01")

    for sid in range(10_000_001, 10_000_001 + n_patients):
        hadm = sid + 20_000_000
        anchor_year = 2150
        rows["patients"].append(dict(subject_id=sid, gender=rng.choice(["F", "M"]),
                                     anchor_age=int(rng.integers(18, 90)), anchor_year=anchor_year,
                                     anchor_year_group=rng.choice(YEAR_GROUPS), dod=None))
        ed_in = base + td(days=int(rng.integers(0, 300)), hours=float(rng.uniform(8, 20)))
        admit = ed_in + td(hours=float(rng.uniform(3, 8)))
        los = int(rng.integers(3, 11))
        disch = admit.normalize() + td(days=los, hours=float(rng.uniform(10, 16)))
        oncology = rng.random() < 0.1
        service = "OMED" if oncology else rng.choice(["MED", "SURG", "CMED", "NMED"])
        rows["admissions"].append(dict(subject_id=sid, hadm_id=hadm, admittime=admit, dischtime=disch,
                                       deathtime=None, admission_type=rng.choice(["EW EMER.", "URGENT", "ELECTIVE"]),
                                       edregtime=ed_in, edouttime=admit, hospital_expire_flag=0))
        rows["services"].append(dict(subject_id=sid, hadm_id=hadm, transfertime=admit,
                                     prev_service=None, curr_service=service))

        # Unit timeline: ED -> ward, sometimes with an ICU stay in the middle.
        ward = "Hematology/Oncology" if oncology else rng.choice(WARDS[:4])
        segments = [("ED", "Emergency Department", ed_in, admit)]
        if rng.random() < 0.15 and los >= 5:
            icu_in = admit + td(days=1)
            icu_out = icu_in + td(days=2)
            segments += [("admit", ward, admit, icu_in), ("transfer", ICU, icu_in, icu_out),
                         ("transfer", ward, icu_out, disch)]
        elif service == "SURG" and rng.random() < 0.6:   # surgery: a few hours in PACU
            pacu_in = admit.normalize() + td(days=1, hours=float(rng.uniform(9, 15)))
            pacu_out = pacu_in + td(hours=float(rng.uniform(2, 5)))
            segments += [("admit", ward, admit, pacu_in), ("transfer", "PACU", pacu_in, pacu_out),
                         ("transfer", ward, pacu_out, disch)]
        else:
            segments.append(("admit", ward, admit, disch))
        for event, unit, t_in, t_out in segments:
            transfer_id += 1
            rows["transfers"].append(dict(subject_id=sid, hadm_id=hadm, transfer_id=transfer_id,
                                          eventtype=event, careunit=unit, intime=t_in, outtime=t_out))
        transfer_id += 1
        rows["transfers"].append(dict(subject_id=sid, hadm_id=hadm, transfer_id=transfer_id,
                                      eventtype="discharge", careunit=None, intime=disch, outtime=None))

        # Patient-specific trajectories.
        state = {i: ITEMS[i][3] * rng.uniform(0.8, 1.2) for i in ITEMS}
        bleeding = rng.random() < 0.15
        heparin_sc = rng.random() < 0.5
        if rng.random() < 0.05:
            rows["prescriptions"].append(dict(subject_id=sid, hadm_id=hadm, starttime=admit,
                                              stoptime=disch, drug="Heparin", route="IV DRIP"))
        if oncology and rng.random() < 0.6:   # inpatient chemotherapy on the first full day
            chemo_t = admit.normalize() + td(days=1, hours=14)
            emar_id += 1
            rows["emar"].append(dict(subject_id=sid, hadm_id=hadm, emar_id=f"{sid}-{emar_id}",
                                     charttime=chemo_t, storetime=chemo_t + td(minutes=5),
                                     medication=rng.choice(["Cytarabine", "CARBOplatin", "Cyclophosphamide"]),
                                     event_txt="Administered"))

        def add_specimen(items, when, priority):
            nonlocal lab_id, specimen
            specimen += 1
            store = when + td(minutes=float(rng.uniform(40, 150)))
            for item in items:
                lab_id += 1
                rows["labevents"].append(dict(labevent_id=lab_id, subject_id=sid, hadm_id=hadm,
                                              specimen_id=specimen, itemid=item, charttime=when,
                                              storetime=store, valuenum=round(state[item], 2),
                                              priority=priority))

        day = admit.normalize()
        add_specimen(CBC + CHEM + COAG, ed_in + td(minutes=30), "STAT")
        while day + td(days=1) < disch:
            day += td(days=1)
            for item in ITEMS:
                lo, hi = ITEMS[item][5], ITEMS[item][6]
                drift = -0.5 if (item == 51222 and bleeding) else 0.0
                state[item] = float(np.clip(state[item] + drift + rng.normal(0, ITEMS[item][4]), lo, hi))
            am = day + td(hours=float(rng.uniform(4.5, 7)))
            if rng.random() < 0.9:
                add_specimen(CBC, am, "ROUTINE")
                add_specimen(CHEM, am, "ROUTINE")
            if rng.random() < 0.15:
                add_specimen(CBC, day + td(hours=float(rng.uniform(13, 18))), "STAT")
            if heparin_sc:
                emar_id += 1
                rows["emar"].append(dict(subject_id=sid, hadm_id=hadm, emar_id=f"{sid}-{emar_id}",
                                         charttime=day + td(hours=9), storetime=day + td(hours=9, minutes=5),
                                         medication="Heparin",
                                         event_txt="Administered"))
            if rng.random() < 0.2:
                emar_id += 1
                rows["emar"].append(dict(subject_id=sid, hadm_id=hadm, emar_id=f"{sid}-{emar_id}",
                                         charttime=day + td(hours=10), storetime=day + td(hours=10, minutes=5),
                                         medication=rng.choice(["Vancomycin", "CefePIME", "Prednisone"]),
                                         event_txt="Administered"))
            if state[51222] < 7.5:   # transfuse after a low hemoglobin
                t = day + td(hours=11)
                emar_id += 1
                poe_n += 1
                rows["emar"].append(dict(subject_id=sid, hadm_id=hadm, emar_id=f"{sid}-{emar_id}",
                                         charttime=t, storetime=t + td(minutes=5), medication="Red Blood Cells", event_txt="Administered"))
                rows["poe"].append(dict(poe_id=f"{sid}-{poe_n}", subject_id=sid, hadm_id=hadm,
                                        ordertime=t - td(hours=1), order_type="Blood Bank",
                                        order_subtype="Red Cell Product Order", transaction_type="New"))
                state[51222] += 1.5

    hosp = out / "hosp"
    hosp.mkdir(parents=True, exist_ok=True)
    for name, data in rows.items():
        pd.DataFrame(data).to_csv(hosp / f"{name}.csv.gz", index=False)
    pd.DataFrame([dict(itemid=i, label=v[0], fluid=v[1], category=v[2]) for i, v in ITEMS.items()]) \
        .to_csv(hosp / "d_labitems.csv.gz", index=False)
    print(f"wrote fake MIMIC hosp tables for {n_patients} patients to {hosp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", type=int, default=600)
    a = ap.parse_args()
    make(Path(a.out).expanduser(), a.patients)
