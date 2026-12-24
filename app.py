from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_model.pkl"
DATA_PATH = BASE_DIR / "student_data.csv"

st.set_page_config(page_title="AI Student Performance Predictor", page_icon="🎓", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def category(mark):
    if mark >= 85:
        return "Excellent"
    if mark >= 70:
        return "Good"
    if mark >= 50:
        return "Average"
    return "Needs Improvement"

st.title("🎓 AI Student Performance Prediction")
st.write("Enter student academic details to estimate their final exam marks.")

saved = load_model()
if saved is None:
    st.error("Model file not found. Run `python train_model.py` first.")
    st.code("python train_model.py")
    st.stop()

model = saved["model"]

with st.sidebar:
    st.header("Student details")
    attendance = st.slider("Attendance (%)", 0, 100, 85)
    study_hours = st.slider("Study hours per day", 0.0, 12.0, 3.0, 0.5)
    previous_marks = st.slider("Previous exam marks", 0, 100, 65)
    assignment_score = st.slider("Assignment score", 0, 100, 70)
    predict = st.button("Predict performance", type="primary", use_container_width=True)

st.subheader("Prediction")
if predict:
    input_data = pd.DataFrame([{
        "attendance": attendance,
        "study_hours": study_hours,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score
    }])
    predicted = float(model.predict(input_data)[0])
    predicted = max(0.0, min(100.0, predicted))
    label = category(predicted)

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated final marks", f"{predicted:.1f}/100")
    c2.metric("Performance category", label)
    c3.metric("Attendance", f"{attendance}%")

    st.progress(int(round(predicted)))
    st.info("This is an estimate from a demonstration model, not a guaranteed exam result.")
    st.subheader("Personalized suggestions")
    suggestions = []
    if attendance < 75:
        suggestions.append("Improve attendance and attend classes regularly.")
    if study_hours < 2:
        suggestions.append("Try a consistent daily study schedule of at least 2 hours.")
    if previous_marks < 50:
        suggestions.append("Revise foundational topics and practise previous question papers.")
    if assignment_score < 60:
        suggestions.append("Complete assignments on time and ask for feedback.")
    if not suggestions:
        suggestions.append("Maintain your current study habits and continue revising regularly.")
    for item in suggestions:
        st.write(f"• {item}")

    report = pd.DataFrame([{
        "attendance": attendance,
        "study_hours": study_hours,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score,
        "estimated_final_marks": round(predicted, 1),
        "performance_category": label
    }])
    st.download_button(
        "Download prediction report (CSV)",
        report.to_csv(index=False).encode("utf-8"),
        file_name="student_prediction_report.csv",
        mime="text/csv"
    )
else:
    st.write("Adjust the values in the sidebar and click **Predict performance**.")

st.divider()
st.subheader("Dataset overview")
if DATA_PATH.exists():
    data = pd.read_csv(DATA_PATH)
    left, right = st.columns(2)
    left.metric("Sample records", len(data))
    right.metric("Average final marks", f"{data['final_marks'].mean():.1f}")
    st.bar_chart(data[["attendance", "previous_marks", "assignment_score", "final_marks"]].mean())
    with st.expander("View sample dataset"):
        st.dataframe(data.head(20), use_container_width=True)

st.caption("Educational demonstration only. The included sample data is synthetic and should not be used for real student assessment.")
