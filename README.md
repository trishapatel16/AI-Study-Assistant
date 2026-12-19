# 🎓 AI Study Assistant / Educational Chatbot

A beginner-friendly **Generative AI (GenAI) & NLP Educational Web Application** built using **Python, Streamlit, Pandas, NumPy, Scikit-learn**, and optional **Google Gemini API** integration.

Designed for **IT Diploma** students to understand difficult concepts in simple English, ask academic questions, generate exam-ready study notes, and practice multiple-choice quizzes.

---

## ✨ Features

1. **Home Dashboard** — Welcome page with live Pandas/NumPy dataset metrics, feature cards, quick navigation buttons, and interactive Altair charts.
2. **AI Educational Chatbot** — Ask academic questions in simple English, click starter prompts, keep full session conversation history, and filter by subject.
3. **Topic Explanation** — Simple explanations, textbook definitions, real-life examples, key exam points, and related topic suggestions.
4. **Study Notes Generator** — Create **Short Revision Notes** or **Detailed Exam Notes** organized with headings and bullets, ready to download as `.md` or `.txt`.
5. **Quiz Generator** — Generate 4-option multiple-choice quizzes by subject and difficulty, calculate scores instantly, and view correct answers with explanations.
6. **Q&A & Dataset Explorer** — Search and filter all 80 curated Q&A entries across 8 IT subjects, view the CSV table, and download the dataset.

---

## 🤖 Honest Dual-Engine Architecture

- **Offline Smart Search Mode (Default — No API Key Needed):**  
  Uses **Scikit-learn `TfidfVectorizer` + `cosine_similarity`** to match student questions against `data/educational_dataset.csv`.  
  *Note: The CSV dataset does **not** train a neural network. It powers fast, honest information retrieval, notes compilation, Q&A browsing, and the quiz bank.*
- **Live Generative AI Mode (Optional — Free Google Gemini API Key):**  
  When enabled in the sidebar with your own API key, the app uses lightweight **Retrieval-Augmented Generation (RAG)**: matching dataset snippets are passed to Google Gemini as grounding context so answers stay accurate and syllabus-aligned, and Gemini can explain or quiz on *any* topic.

---

## 📁 Project Structure

```text
AI-Study-Assistant/
├── app.py                              # Main Streamlit web application
├── requirements.txt                    # Python libraries needed to run the project
├── .env.example                        # Safe template for optional Gemini API key
├── .gitignore                          # Keeps .env and temporary files off GitHub
├── README.md                           # Project guide and setup instructions
├── data/
│   └── educational_dataset.csv         # 80 curated records across 8 IT subjects
├── src/
│   ├── __init__.py                     # Marks src as a Python package
│   ├── data_loader.py                  # Loads/validates CSV with Pandas & NumPy
│   ├── nlp_engine.py                   # Scikit-learn TF-IDF + Cosine Similarity search
│   ├── ai_service.py                   # Optional Google Gemini REST API helper
│   └── ui_theme.py                     # Blue-and-white CSS styling & card components
├── reports/
│   ├── AI_Study_Assistant_Report.pdf   # College submission PDF report
│   └── screenshots/                    # App screenshots included in the report
└── scripts/
    └── generate_report.py              # Script that generates the PDF report
```

---

## 🛠️ How to Install and Run (Beginner Steps)

### Step 1: Open a Terminal inside this project folder
Open PowerShell or Command Prompt and move into the project folder:

```powershell
cd C:\AI-Study-Assistant
```

### Step 2: Install the required Python libraries

```powershell
py -3.14 -m pip install -r requirements.txt
```

*(If your computer only has one Python installation, `python -m pip install -r requirements.txt` also works.)*

### Step 3: Run the Streamlit web app

```powershell
py -3.14 -m streamlit run app.py
```

Your browser will automatically open at `http://localhost:8501`.

---

## 🔑 Optional: Enabling Live Google Gemini AI

The app works **100% offline** with zero setup. If you also want live Generative AI responses for any topic:

1. Visit [Google AI Studio](https://aistudio.google.com/) and create a free API key.
2. Either:
   - Paste it temporarily into the **Gemini API Key** password box in the app sidebar, **OR**
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=your_actual_key`.
3. **Important:** Never commit `.env` or paste your key into `app.py` or GitHub!

---

## 📦 College Mandatory Submission Files

| # | Requirement | File Location |
|---|---|---|
| 1 | Code File | `app.py` (with helper modules in `src/`) |
| 2 | Dataset (CSV) | `data/educational_dataset.csv` |
| 3 | Requirements File | `requirements.txt` |
| 4 | Project Report (PDF) | `reports/AI_Study_Assistant_Report.pdf` |

---

## 🚀 How to Upload to a Public GitHub Repository

1. Go to [GitHub](https://github.com) and create a new **Public** repository named `AI-Study-Assistant`.
2. In PowerShell inside `C:\AI-Study-Assistant`, run:
   ```powershell
   git init
   git add .
   git commit -m "Initial commit: AI Study Assistant project"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/AI-Study-Assistant.git
   git push -u origin main
   ```
3. Double-check on GitHub that `.env` is **not** uploaded (our `.gitignore` blocks it automatically).

---

## 📜 License & Academic Integrity

Created as an educational IT Diploma internship project. Always verify AI-generated explanations against official textbooks and teacher notes.
