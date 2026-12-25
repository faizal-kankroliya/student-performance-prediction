"""Creates the synthetic dataset (not real student records)."""
import numpy as np, pandas as pd
r = np.random.default_rng(42); n = 600
d = pd.DataFrame({"study_hours": r.uniform(0.5, 8, n).round(1),
    "attendance": r.uniform(45, 100, n).round(), "previous_score": r.uniform(35, 95, n).round(),
    "assignments_completed": r.integers(2, 11, n), "sleep_hours": r.uniform(4, 9, n).round(1)})
d["final_score"] = (-8 + 3.2*d.study_hours + .22*d.attendance + .45*d.previous_score
    + 1.2*d.assignments_completed + 1.1*d.sleep_hours + r.normal(0, 4, n)).clip(0, 100).round(1)
d.to_csv("student_data.csv", index=False)
