"""Generate a synthetic student-result dataset with NumPy.

Features: study hours/day, attendance %, previous exam marks,
sleep hours, assignments completed %. Target: final exam marks (0-100).
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1000

study_hours = rng.uniform(0.5, 10, N).round(1)
attendance = rng.uniform(40, 100, N).round(1)
previous_marks = np.clip(rng.normal(65, 15, N), 20, 100).round(1)
sleep_hours = rng.uniform(4, 9.5, N).round(1)
assignments = rng.uniform(0, 100, N).round(1)

final_marks = (
    study_hours * 3.2
    + attendance * 0.22
    + previous_marks * 0.35
    + sleep_hours * 1.1
    + assignments * 0.12
    + rng.normal(0, 4, N)          # noise
)
final_marks = np.clip(final_marks, 0, 100).round(1)

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance_pct": attendance,
    "previous_marks": previous_marks,
    "sleep_hours": sleep_hours,
    "assignments_pct": assignments,
    "final_marks": final_marks,
})
df.to_csv("data/student_results.csv", index=False)
print(f"Wrote {len(df)} rows to data/student_results.csv")
print(df.describe().round(1))
