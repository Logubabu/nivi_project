# AI Student Performance Prediction System

A beginner-friendly Python project using Streamlit and Random Forest Regression.

## Features
- Enter attendance, study hours, previous marks and assignment score.
- Estimate final exam marks.
- Show a performance category and simple study suggestions.
- Download a CSV prediction report.
- View a sample dataset overview.

## Requirements
- Python 3.10 or newer
- Internet connection for the first package installation

## Run locally

Open a terminal in this folder and run:

```bash
python -m venv .venv
```

Windows:
```powershell
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies and train the model:

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

The application opens in your browser, usually at `http://localhost:8501`.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload all project files.
2. Open Streamlit Community Cloud and sign in with GitHub.
3. Choose the repository and select `app.py` as the main file.
4. Deploy. The app requires `student_model.pkl`; generate it with `python train_model.py` and include it in the repository, or add a build step in your deployment workflow.

## Dataset note
`student_data.csv` contains synthetic demonstration records generated for this project. The model's scores and predictions are not evidence of real-world accuracy. For a meaningful academic evaluation, replace it with an appropriately consented, representative dataset, document its source, and evaluate on held-out real data.

## Project structure

```text
student-ai-prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── student_data.csv
├── README.md
└── .gitignore
```

`student_model.pkl` is generated after running `python train_model.py`.
