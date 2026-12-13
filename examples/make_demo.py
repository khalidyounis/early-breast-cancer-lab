"""Writes demo_exams.csv: made-up screening exams, so every tool can be tried without any patient data.

  python examples/make_demo.py

The table has a baseline score, a "good idea" that adds real signal, and a "shortcut idea" that only reads
which site the exam came from (cases are more common at site B).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
rows = []
for person in range(4000):
    site = "B" if rng.random() < 0.4 else "A"
    is_case = rng.random() < (0.12 if site == "B" else 0.05)
    risk = rng.normal(0.9 if is_case else 0.0)          # what the baseline sees
    extra = rng.normal(0.6 if is_case else 0.0)         # a second, independent signal
    for visit in range(int(rng.integers(1, 4))):
        rows.append({
            "exam": f"{person}_{visit}", "person": person, "case": int(is_case), "site": site, "year": 2015 + visit,
            "baseline": risk + rng.normal(0, 0.6),
            "good_idea": risk + extra + rng.normal(0, 0.6),
            "shortcut_idea": (1.0 if site == "B" else 0.0) + rng.normal(0, 0.5),
        })
pd.DataFrame(rows).to_csv("demo_exams.csv", index=False)
print("wrote demo_exams.csv:", len(rows), "exams")
