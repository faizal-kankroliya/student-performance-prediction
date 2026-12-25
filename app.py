"""Student Performance Prediction System. Run: python app.py"""
from pathlib import Path
import pandas as pd
from flask import Flask, request, render_template_string
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

FIELDS = {  # column: (label, min, max, default)
    "study_hours": ("Study hours per day", 0.5, 8, 4),
    "attendance": ("Attendance (%)", 45, 100, 80),
    "previous_score": ("Previous exam score", 35, 95, 65),
    "assignments_completed": ("Assignments completed (out of 10)", 2, 10, 7),
    "sleep_hours": ("Sleep hours per day", 4, 9, 7)}

data = pd.read_csv(Path(__file__).parent / "student_data.csv")
X_train, X_test, y_train, y_test = train_test_split(
    data[list(FIELDS)], data["final_score"], test_size=0.2, random_state=42)
results = {}
for name, m in [("Linear Regression", LinearRegression()),
                ("Random Forest", RandomForestRegressor(n_estimators=200, random_state=42))]:
    pred = m.fit(X_train, y_train).predict(X_test)
    results[name] = (m, mean_absolute_error(y_test, pred), r2_score(y_test, pred))
best = max(results, key=lambda k: results[k][2])
model = results[best][0]

PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Student Performance Prediction</title>
<style>body{font-family:Arial;max-width:640px;margin:24px auto;padding:0 16px;background:#f5f7fb}
h1{color:#1e3a8a}form,.box{background:#fff;padding:18px;border-radius:10px;margin-bottom:14px}
label{display:block;margin-bottom:10px}input{width:100%;padding:8px;box-sizing:border-box}
button{background:#1e3a8a;color:#fff;border:0;padding:10px 24px;border-radius:6px}</style>
<h1>Student Performance Prediction</h1>
<form method=post>{% for k,f in fields.items() %}<label>{{f[0]}}
<input type=number step=any required name={{k}} min={{f[1]}} max={{f[2]}} value="{{values[k]}}"></label>{% endfor %}
<button>Predict score</button></form>
{% if score is not none %}<div class=box><h2>Predicted final score: {{score}} / 100</h2>
<p>Performance level: <b>{{level}}</b></p></div>{% endif %}
<div class=box><b>Model comparison (test data)</b>{% for n,r in results.items() %}
<p>{{n}}: MAE {{'%.2f'%r[1]}}, R² {{'%.3f'%r[2]}}</p>{% endfor %}Model used: {{best}}</div>"""

def predict(values):
    s = float(model.predict(pd.DataFrame([values])[list(FIELDS)])[0])
    s = round(max(0, min(100, s)), 1)
    return s, "Good" if s >= 70 else "Average" if s >= 50 else "Needs improvement"

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    values = {k: f[3] for k, f in FIELDS.items()}
    score = level = None
    if request.method == "POST":
        try:
            values = {k: float(request.form[k]) for k in FIELDS}
        except (KeyError, ValueError):
            return "Please enter a number in every field.", 400
        if not all(f[1] <= values[k] <= f[2] for k, f in FIELDS.items()):
            return "A value is outside the allowed range.", 400
        score, level = predict(values)
    return render_template_string(PAGE, fields=FIELDS, values=values, score=score,
                                  level=level, results=results, best=best)

if __name__ == "__main__":
    app.run()
