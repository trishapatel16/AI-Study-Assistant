"""
generate_report.py
------------------
Generates a professional, blue-and-white PDF project report for college
submission at:
    reports/AI_Study_Assistant_Report.pdf

Includes live dataset statistics from data/educational_dataset.csv and embeds
all available app screenshots from reports/screenshots/.
"""

from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

DATASET_PATH = ROOT_DIR / "data" / "educational_dataset.csv"
SCREENSHOT_DIR = ROOT_DIR / "reports" / "screenshots"
OUTPUT_PDF = ROOT_DIR / "reports" / "AI_Study_Assistant_Report.pdf"

# Blue-and-white theme palette matching the Streamlit UI
NAVY = colors.HexColor("#0F2952")
PRIMARY_BLUE = colors.HexColor("#1D4ED8")
ACCENT_BLUE = colors.HexColor("#2563EB")
LIGHT_BLUE = colors.HexColor("#EFF6FF")
BORDER_BLUE = colors.HexColor("#BFDBFE")
TEXT_DARK = colors.HexColor("#1E293B")
TEXT_MUTED = colors.HexColor("#64748B")
ROW_ALT = colors.HexColor("#F8FAFC")


def load_stats():
    df = pd.read_csv(DATASET_PATH, encoding="utf-8", keep_default_na=False)
    subj_counts = df["subject"].value_counts().sort_index()
    diff_counts = df["difficulty"].value_counts()
    avg_words = float(
        np.mean(df["answer"].apply(lambda x: len(str(x).split())).to_numpy(dtype=float))
    )
    return df, subj_counts, diff_counts, round(avg_words, 1)


def make_architecture_diagram() -> Drawing:
    """Create a clean vector architecture flowchart for the Working Methodology section."""
    d = Drawing(500, 175)

    # Background container
    d.add(Rect(0, 0, 500, 175, rx=8, ry=8, fillColor=LIGHT_BLUE, strokeColor=BORDER_BLUE, strokeWidth=1))

    def box(x, y, w, h, title, sub, fill=colors.white, stroke=PRIMARY_BLUE, text_col=NAVY):
        d.add(Rect(x, y, w, h, rx=6, ry=6, fillColor=fill, strokeColor=stroke, strokeWidth=1.2))
        d.add(String(x + w / 2, y + h - 18, title, fontName="Helvetica-Bold", fontSize=8.5,
                     fillColor=text_col, textAnchor="middle"))
        if sub:
            d.add(String(x + w / 2, y + 10, sub, fontName="Helvetica", fontSize=6.8,
                         fillColor=TEXT_MUTED if fill == colors.white else colors.HexColor("#DBEAFE"),
                         textAnchor="middle"))

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=PRIMARY_BLUE, strokeWidth=1.3))
        if x2 > x1:
            d.add(Polygon([x2, y2, x2 - 6, y2 + 3.2, x2 - 6, y2 - 3.2],
                          fillColor=PRIMARY_BLUE, strokeColor=PRIMARY_BLUE))
        elif y2 < y1:
            d.add(Polygon([x2, y2, x2 - 3.2, y2 + 6, x2 + 3.2, y2 + 6],
                          fillColor=PRIMARY_BLUE, strokeColor=PRIMARY_BLUE))

    # Top row flow
    box(16, 108, 92, 42, "Student User", "Browser UI", fill=NAVY, stroke=NAVY, text_col=colors.white)
    box(134, 108, 108, 42, "Streamlit App", "6 Learning Pages", fill=PRIMARY_BLUE, stroke=PRIMARY_BLUE, text_col=colors.white)
    box(268, 108, 108, 42, "TF-IDF Engine", "Scikit-learn Search")
    box(400, 108, 84, 42, "CSV Dataset", "80 Study Rows")

    arrow(108, 129, 134, 129)
    arrow(242, 129, 268, 129)
    arrow(376, 129, 400, 129)

    # Bottom row optional RAG / Gemini flow & Output
    box(134, 24, 122, 46, "Offline Mode", "Matched Q&A, Notes, Quiz")
    box(282, 24, 122, 46, "Optional Gemini API", "RAG Context + GenAI",
        fill=colors.HexColor("#DBEAFE"), stroke=ACCENT_BLUE, text_col=NAVY)
    box(422, 24, 62, 46, "Output", "UI / Export", fill=NAVY, stroke=NAVY, text_col=colors.white)

    arrow(188, 108, 188, 70)
    arrow(322, 108, 322, 70)
    arrow(256, 47, 282, 47)
    arrow(404, 47, 422, 47)

    # Labels
    d.add(String(250, 84, "Matches passed as grounding context (RAG) when Live Gemini AI is enabled",
                 fontName="Helvetica-Oblique", fontSize=6.8, fillColor=TEXT_MUTED, textAnchor="middle"))
    return d


def header_footer(canvas, doc):
    """Draw clean page header and footer on all content pages (skip cover page)."""
    canvas.saveState()
    page_num = canvas.getPageNumber()
    if page_num > 1:
        width, height = A4
        # Top subtle accent bar
        canvas.setStrokeColor(BORDER_BLUE)
        canvas.setLineWidth(0.75)
        canvas.line(0.65 * inch, height - 0.55 * inch, width - 0.65 * inch, height - 0.55 * inch)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(PRIMARY_BLUE)
        canvas.drawString(0.65 * inch, height - 0.48 * inch, "AI STUDY ASSISTANT  |  PROJECT REPORT")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawRightString(width - 0.65 * inch, height - 0.48 * inch, "Generative AI (GenAI) Category")

        # Bottom footer
        canvas.line(0.65 * inch, 0.55 * inch, width - 0.65 * inch, 0.55 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(0.65 * inch, 0.39 * inch, "IT Diploma Internship Submission")
        canvas.drawRightString(width - 0.65 * inch, 0.39 * inch, f"Page {page_num}")
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        "CoverTitle", fontName="Helvetica-Bold", fontSize=26, leading=32,
        textColor=colors.white, alignment=TA_LEFT, spaceAfter=10
    ))
    styles.add(ParagraphStyle(
        "CoverSub", fontName="Helvetica", fontSize=12.5, leading=18,
        textColor=colors.HexColor("#DBEAFE"), alignment=TA_LEFT
    ))
    styles.add(ParagraphStyle(
        "SectionH1", fontName="Helvetica-Bold", fontSize=15, leading=19,
        textColor=NAVY, spaceBefore=14, spaceAfter=6, keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        "SectionH2", fontName="Helvetica-Bold", fontSize=11.5, leading=15,
        textColor=PRIMARY_BLUE, spaceBefore=10, spaceAfter=4, keepWithNext=True
    ))
    styles.add(ParagraphStyle(
        "BodyTextCustom", fontName="Helvetica", fontSize=9.6, leading=14.2,
        textColor=TEXT_DARK, alignment=TA_JUSTIFY, spaceAfter=6
    ))
    styles.add(ParagraphStyle(
        "BulletCustom", fontName="Helvetica", fontSize=9.4, leading=13.6,
        textColor=TEXT_DARK, leftIndent=14, spaceAfter=3.5
    ))
    styles.add(ParagraphStyle(
        "CaptionCustom", fontName="Helvetica-Oblique", fontSize=8.5, leading=11.5,
        textColor=TEXT_MUTED, alignment=TA_CENTER, spaceBefore=4, spaceAfter=10
    ))
    styles.add(ParagraphStyle(
        "TableCell", fontName="Helvetica", fontSize=8.6, leading=11.8, textColor=TEXT_DARK
    ))
    styles.add(ParagraphStyle(
        "TableHeader", fontName="Helvetica-Bold", fontSize=8.8, leading=11.5, textColor=colors.white
    ))
    return styles


def styled_table(data, col_widths, header_bg=NAVY):
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.8),
        ("ALIGN", (0, 0), (-1, 0), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER_BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
    ]))
    return tbl


def section_bar(title_text, styles):
    return KeepTogether([
        Paragraph(title_text, styles["SectionH1"]),
        Table([[""]], colWidths=[7.1 * inch], rowHeights=[2.2],
              style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACCENT_BLUE),
                                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                ("TOPPADDING", (0, 0), (-1, -1), 0),
                                ("BOTTOMPADDING", (0, 0), (-1, -1), 0)])),
        Spacer(1, 7),
    ])


def generate_pdf():
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    df, subj_counts, diff_counts, avg_words = load_stats()
    styles = build_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.72 * inch,
        bottomMargin=0.68 * inch,
        title="AI Study Assistant Project Report",
        author="IT Diploma Student",
    )

    story = []

    # ------------------------------------------------------------------
    # COVER PAGE
    # ------------------------------------------------------------------
    cover_banner = Table(
        [[
            Paragraph("PROJECT CATEGORY: GENERATIVE AI (GenAI)",
                      ParagraphStyle("Badge", fontName="Helvetica-Bold", fontSize=9,
                                     textColor=colors.HexColor("#BFDBFE"), spaceAfter=14))
        ], [
            Paragraph("AI STUDY ASSISTANT /<br/>EDUCATIONAL CHATBOT", styles["CoverTitle"])
        ], [
            Paragraph(
                "An Interactive Python &amp; Streamlit Learning Companion featuring "
                "Scikit-learn TF-IDF Retrieval, Optional Google Gemini Generative AI, "
                "Study Notes Generation, and Self-Assessment Quizzes.",
                styles["CoverSub"]
            )
        ]],
        colWidths=[6.9 * inch],
    )
    cover_banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 28),
        ("RIGHTPADDING", (0, 0), (-1, -1), 28),
        ("TOPPADDING", (0, 0), (0, 0), 34),
        ("BOTTOMPADDING", (0, -1), (0, -1), 34),
        ("LINEBELOW", (0, -1), (0, -1), 6, ACCENT_BLUE),
    ]))

    story.append(Spacer(1, 0.35 * inch))
    story.append(cover_banner)
    story.append(Spacer(1, 0.55 * inch))

    meta_rows = [
        [Paragraph("<b>Submission Detail</b>", styles["TableHeader"]),
         Paragraph("<b>Information</b>", styles["TableHeader"])],
        [Paragraph("Project Title", styles["TableCell"]),
         Paragraph("AI Study Assistant / Educational Chatbot", styles["TableCell"])],
        [Paragraph("Category", styles["TableCell"]),
         Paragraph("Generative AI (GenAI)", styles["TableCell"])],
        [Paragraph("Program / Role", styles["TableCell"]),
         Paragraph("IT Diploma — Internship Project Submission", styles["TableCell"])],
        [Paragraph("Core Technologies", styles["TableCell"]),
         Paragraph("Python, Streamlit, Pandas, NumPy, Scikit-learn, Altair, ReportLab", styles["TableCell"])],
        [Paragraph("Optional Live AI", styles["TableCell"]),
         Paragraph("Google Gemini API (user-provided key via .env / sidebar; never hardcoded)", styles["TableCell"])],
        [Paragraph("Dataset Summary", styles["TableCell"]),
         Paragraph(f"{len(df)} curated records across {df['subject'].nunique()} IT subjects (CSV format)", styles["TableCell"])],
        [Paragraph("Submission Date", styles["TableCell"]),
         Paragraph(datetime.now().strftime("%B %d, %Y"), styles["TableCell"])],
    ]
    story.append(styled_table(meta_rows, [2.1 * inch, 4.8 * inch], header_bg=PRIMARY_BLUE))
    story.append(Spacer(1, 0.45 * inch))

    # Mandatory files highlight card on cover
    checklist_box = Table(
        [[Paragraph(
            "<b>College Mandatory Submission Files Included</b><br/><br/>"
            "1. <b>Code File:</b> app.py (plus modular helpers in src/)<br/>"
            "2. <b>Dataset:</b> data/educational_dataset.csv (80 records, 18 columns, 8 subjects)<br/>"
            "3. <b>Requirements File:</b> requirements.txt<br/>"
            "4. <b>Project Report:</b> reports/AI_Study_Assistant_Report.pdf (this document)",
            ParagraphStyle("CardTxt", fontName="Helvetica", fontSize=9.4, leading=14.8, textColor=NAVY)
        )]],
        colWidths=[6.9 * inch],
    )
    checklist_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BLUE),
        ("BOX", (0, 0), (-1, -1), 1.2, ACCENT_BLUE),
        ("LEFTPADDING", (0, 0), (-1, -1), 18),
        ("RIGHTPADDING", (0, 0), (-1, -1), 18),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
    ]))
    story.append(checklist_box)
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 2: INTRO, OBJECTIVES, PROBLEM STATEMENT, TECHNOLOGIES
    # ------------------------------------------------------------------
    story.append(section_bar("1. Introduction", styles))
    story.append(Paragraph(
        "The <b>AI Study Assistant / Educational Chatbot</b> is an interactive web application "
        "developed to help IT Diploma and computer science students learn core technical concepts "
        "more effectively. Many beginners struggle with dense textbook definitions, scattered "
        "notes, and limited opportunities for quick self-testing before examinations. This project "
        "combines structured educational content, Natural Language Processing (NLP) search, "
        "interactive quizzes, and optional Generative AI into a single, clean blue-and-white "
        "Streamlit dashboard.",
        styles["BodyTextCustom"],
    ))
    story.append(Paragraph(
        "A key strength of this project is <b>academic honesty and accessibility</b>: it runs "
        "completely offline with zero cost using a curated CSV dataset and Scikit-learn's "
        "TF-IDF + Cosine Similarity engine. Students who wish to unlock open-ended Generative AI "
        "capabilities can optionally connect their own free-tier Google Gemini API key without "
        "ever exposing secrets inside the source code.",
        styles["BodyTextCustom"],
    ))

    story.append(section_bar("2. Project Objectives", styles))
    objectives = [
        "Build a beginner-friendly, responsive web dashboard using Python and Streamlit.",
        "Provide an interactive Educational Chatbot that explains concepts in simple English and remembers session history.",
        "Offer structured Topic Explanations with real-world examples and important exam points.",
        "Generate Short Revision Notes and Detailed Exam Notes with one-click download (.md / .txt).",
        "Develop a Quiz Generator with 4-option MCQs, instant scoring, accuracy percentage, and explanations.",
        "Maintain a clean, verified CSV dataset used directly across search, Q&A, notes, analytics, and quizzes.",
        "Integrate optional Google Gemini API using secure environment variable handling and clear error messages.",
    ]
    for obj in objectives:
        story.append(Paragraph(f"• {obj}", styles["BulletCustom"]))

    story.append(section_bar("3. Problem Statement", styles))
    story.append(Paragraph(
        "Diploma students often face three major study hurdles: (1) academic concepts such as "
        "database normalization, CPU scheduling, OSI layers, and recursion are frequently explained "
        "in overly formal language; (2) revision materials—definitions, examples, notes, and practice "
        "questions—are scattered across multiple websites and PDFs; and (3) many online AI tools "
        "require paid subscriptions or hide where their answers come from. Therefore, there is a "
        "clear need for an affordable, transparent, all-in-one study assistant tailored to "
        "beginner IT students.",
        styles["BodyTextCustom"],
    ))

    story.append(section_bar("4. Technologies Used", styles))
    tech_rows = [
        [Paragraph("<b>Technology</b>", styles["TableHeader"]),
         Paragraph("<b>Category</b>", styles["TableHeader"]),
         Paragraph("<b>Purpose in This Project</b>", styles["TableHeader"])],
        [Paragraph("Python 3.14", styles["TableCell"]),
         Paragraph("Language", styles["TableCell"]),
         Paragraph("Core programming language powering logic, data pipelines, and report generation.", styles["TableCell"])],
        [Paragraph("Streamlit", styles["TableCell"]),
         Paragraph("Web UI Framework", styles["TableCell"]),
         Paragraph("Builds the interactive dashboard, sidebar navigation, chat UI, forms, and downloads.", styles["TableCell"])],
        [Paragraph("Pandas &amp; NumPy", styles["TableCell"]),
         Paragraph("Data Processing", styles["TableCell"]),
         Paragraph("Loads CSV dataset safely, calculates dashboard metrics, filters rows, and samples quizzes.", styles["TableCell"])],
        [Paragraph("Scikit-learn", styles["TableCell"]),
         Paragraph("NLP / Retrieval", styles["TableCell"]),
         Paragraph("Powers TF-IDF vectorization and Cosine Similarity matching for offline Q&amp;A search.", styles["TableCell"])],
        [Paragraph("Altair", styles["TableCell"]),
         Paragraph("Visualization", styles["TableCell"]),
         Paragraph("Renders interactive bar and donut charts showing subject and difficulty coverage.", styles["TableCell"])],
        [Paragraph("Google Gemini API", styles["TableCell"]),
         Paragraph("Generative AI (Opt.)", styles["TableCell"]),
         Paragraph("Optional live LLM integration via safe REST calls with dataset context (RAG).", styles["TableCell"])],
        [Paragraph("python-dotenv / Requests", styles["TableCell"]),
         Paragraph("Config &amp; HTTP", styles["TableCell"]),
         Paragraph("Loads optional API keys securely from .env and executes Gemini REST API calls.", styles["TableCell"])],
        [Paragraph("ReportLab &amp; Pillow", styles["TableCell"]),
         Paragraph("Reporting", styles["TableCell"]),
         Paragraph("Generates this formatted PDF report with tables, diagrams, and embedded screenshots.", styles["TableCell"])],
    ]
    story.append(styled_table(tech_rows, [1.55 * inch, 1.35 * inch, 4.0 * inch]))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # PAGE 3: SYSTEM FEATURES, METHODOLOGY, DATASET OVERVIEW
    # ------------------------------------------------------------------
    story.append(section_bar("5. System Features", styles))
    feat_rows = [
        [Paragraph("<b>Feature Module</b>", styles["TableHeader"]),
         Paragraph("<b>Key Capabilities</b>", styles["TableHeader"])],
        [Paragraph("Home Dashboard", styles["TableCell"]),
         Paragraph("Blue-white welcome banner, 4 live KPI cards, 6 feature cards with quick-jump buttons, Altair subject &amp; difficulty charts, and academic transparency note.", styles["TableCell"])],
        [Paragraph("AI Educational Chatbot", styles["TableCell"]),
         Paragraph("Modern chat interface with starter prompts, subject filter, Simple English toggle, Clear Chat button, session history, and honest source badges.", styles["TableCell"])],
        [Paragraph("Topic Explanation", styles["TableCell"]),
         Paragraph("Accepts any topic or quick-pick selection across 3 levels (Simple Beginner, Exam-Ready, Deep Dive), showing definitions, examples, exam points, and related topics.", styles["TableCell"])],
        [Paragraph("Study Notes Generator", styles["TableCell"]),
         Paragraph("Produces Short Revision Notes or Detailed Exam Notes organized with headings and bullets, plus working Download (.md) and Download (.txt) buttons.", styles["TableCell"])],
        [Paragraph("Quiz Generator", styles["TableCell"]),
         Paragraph("Filters by subject, difficulty, and count (3–10 MCQs). Calculates exact score, percentage, grade feedback, progress bar, and color-coded answer explanations.", styles["TableCell"])],
        [Paragraph("Q&amp;A &amp; Dataset Explorer", styles["TableCell"]),
         Paragraph("Searchable, filterable academic Q&amp;A bank across all 8 subjects, full CSV table preview via st.dataframe, and one-click CSV dataset download.", styles["TableCell"])],
    ]
    story.append(styled_table(feat_rows, [1.85 * inch, 5.05 * inch]))

    story.append(section_bar("6. Working Methodology &amp; Architecture", styles))
    story.append(make_architecture_diagram())
    story.append(Paragraph(
        "Figure 1: System architecture showing offline TF-IDF retrieval and optional Gemini RAG workflow.",
        styles["CaptionCustom"],
    ))
    story.append(Paragraph(
        "<b>Important Note on Dataset Usage (Academic Honesty):</b> The CSV dataset is "
        "<b>not</b> used to train a neural network or fine-tune a Large Language Model. "
        "Instead, when the app runs offline, Scikit-learn's <i>TfidfVectorizer</i> converts "
        "each record's topic, subject, question, answer, explanation, and key points into numeric "
        "vectors. When a student asks a question, it computes <i>cosine similarity</i> against "
        "every record and ranks the best matches using NumPy.",
        styles["BodyTextCustom"],
    ))
    story.append(Paragraph(
        "<b>Optional Generative AI (RAG) Mode:</b> When a student enables <i>Live Gemini AI</i> "
        "in the sidebar and supplies their own API key (via session input or a local gitignored "
        "<code>.env</code> file), the app sends the API key safely inside the <code>x-goog-api-key</code> "
        "HTTP header. Top TF-IDF matching rows are included in the prompt as grounding context so "
        "Gemini generates fluent, syllabus-aligned explanations, notes, and custom MCQs while "
        "reducing hallucinations. If the API call fails (e.g., invalid key or no internet), "
        "clear error messages are shown without crashing the app.",
        styles["BodyTextCustom"],
    ))

    story.append(section_bar("7. Educational Dataset Overview", styles))
    story.append(Paragraph(
        f"The dataset file <b>data/educational_dataset.csv</b> contains <b>{len(df)} curated, "
        f"verified study records</b> covering <b>{df['subject'].nunique()} core IT Diploma subjects</b>, "
        f"with <b>18 columns</b> (zero missing cells). Average concise answer length is "
        f"<b>{avg_words} words</b>. Difficulty distribution is: "
        f"Beginner ({int(diff_counts.get('Beginner', 0))}), "
        f"Intermediate ({int(diff_counts.get('Intermediate', 0))}), and "
        f"Advanced ({int(diff_counts.get('Advanced', 0))}).",
        styles["BodyTextCustom"],
    ))

    subj_rows = [[Paragraph("<b>Subject Name</b>", styles["TableHeader"]),
                  Paragraph("<b>Records</b>", styles["TableHeader"]),
                  Paragraph("<b>Practice MCQs</b>", styles["TableHeader"]),
                  Paragraph("<b>Sample Topics Covered</b>", styles["TableHeader"])]]
    for subj, count in subj_counts.items():
        sample_topics = ", ".join(df[df["subject"] == subj]["topic"].head(3).tolist())
        subj_rows.append([
            Paragraph(str(subj), styles["TableCell"]),
            Paragraph(str(int(count)), styles["TableCell"]),
            Paragraph(str(int(count)), styles["TableCell"]),
            Paragraph(sample_topics, styles["TableCell"]),
        ])
    story.append(styled_table(subj_rows, [1.95 * inch, 0.72 * inch, 0.95 * inch, 3.28 * inch], header_bg=PRIMARY_BLUE))
    story.append(PageBreak())

    # ------------------------------------------------------------------
    # SCREENSHOTS PAGES
    # ------------------------------------------------------------------
    story.append(section_bar("8. Application Screenshots", styles))
    screenshot_specs = [
        ("01_home_dashboard.png", "Figure 2: Home Dashboard — KPI cards, feature cards, and Altair dataset charts."),
        ("02_ai_chatbot.png", "Figure 3: AI Educational Chatbot — Interactive Q&A with source badge and session history."),
        ("03_topic_explanation.png", "Figure 4: Topic Explanation — Simple explanation, textbook definition, example, and exam points."),
        ("04_study_notes.png", "Figure 5: Study Notes Generator — Structured revision notes with .md/.txt download buttons."),
        ("05_quiz_generator.png", "Figure 6: Quiz Generator — 4-option MCQs, instant score cards, and answer explanations."),
        ("06_qa_dataset_explorer.png", "Figure 7: Q&A & Dataset Explorer — Filterable Q&A cards and CSV table preview."),
    ]

    found_any = False
    added_on_page = 0
    for filename, caption in screenshot_specs:
        img_path = SCREENSHOT_DIR / filename
        if not img_path.exists():
            continue
        found_any = True
        with PILImage.open(img_path) as im:
            w_px, h_px = im.size
        max_w = 6.7 * inch
        max_h = 3.85 * inch
        scale = min(max_w / w_px, max_h / h_px)
        img_flow = Image(str(img_path), width=w_px * scale, height=h_px * scale)
        framed = Table([[img_flow]], colWidths=[w_px * scale + 6])
        framed.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.9, BORDER_BLUE),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(KeepTogether([framed, Paragraph(caption, styles["CaptionCustom"]), Spacer(1, 8)]))
        added_on_page += 1
        if added_on_page == 2:
            story.append(PageBreak())
            added_on_page = 0

    if not found_any:
        story.append(Paragraph(
            "Screenshots have not yet been saved into reports/screenshots/. "
            "Run the Streamlit application and place captured PNG screenshots in that folder, "
            "then re-run scripts/generate_report.py.",
            styles["BodyTextCustom"],
        ))
    elif added_on_page != 0:
        story.append(PageBreak())

    # ------------------------------------------------------------------
    # FINAL PAGE: TESTING, CONCLUSION, FUTURE SCOPE, SUBMISSION
    # ------------------------------------------------------------------
    story.append(section_bar("9. Testing &amp; Verification Results", styles))
    test_rows = [
        [Paragraph("<b>Test Case</b>", styles["TableHeader"]),
         Paragraph("<b>Method / Input</b>", styles["TableHeader"]),
         Paragraph("<b>Expected Output</b>", styles["TableHeader"]),
         Paragraph("<b>Status</b>", styles["TableHeader"])],
        [Paragraph("Python Syntax Check", styles["TableCell"]),
         Paragraph("py_compile on app.py &amp; src/*.py", styles["TableCell"]),
         Paragraph("Zero syntax or import errors", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("Dataset Integrity", styles["TableCell"]),
         Paragraph("Pandas load_dataset() validation", styles["TableCell"]),
         Paragraph("80 rows, 18 columns, 0 empty cells", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("Literal 'None' Quiz Option", styles["TableCell"]),
         Paragraph("Python Functions quiz option C", styles["TableCell"]),
         Paragraph("Preserved as string 'None' (not NaN)", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("TF-IDF Similarity Search", styles["TableCell"]),
         Paragraph("5 realistic IT queries + 1 gibberish", styles["TableCell"]),
         Paragraph("Exact topics matched; gibberish rejected", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("Exact Topic Matching", styles["TableCell"]),
         Paragraph("Topic query 'Normalization'", styles["TableCell"]),
         Paragraph("100% match with explanation &amp; example", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("Quiz Sampling &amp; Scoring", styles["TableCell"]),
         Paragraph("5 MCQs, Python Programming", styles["TableCell"]),
         Paragraph("Valid A-D options, score + explanations", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("Missing API Key Safety", styles["TableCell"]),
         Paragraph("call_gemini() with empty key", styles["TableCell"]),
         Paragraph("Graceful friendly error, no crash/leak", styles["TableCell"]),
         Paragraph("<b>PASS</b>", styles["TableCell"])],
        [Paragraph("End-to-End Browser UI", styles["TableCell"]),
         Paragraph("All 6 pages on localhost:8501", styles["TableCell"]),
         Paragraph("Clean layout, charts, buttons, downloads", styles["TableCell"]),
         Paragraph("<b>PENDING</b>", styles["TableCell"])],
    ]
    story.append(styled_table(test_rows, [1.55 * inch, 1.85 * inch, 2.55 * inch, 0.95 * inch]))

    story.append(section_bar("10. Conclusion", styles))
    story.append(Paragraph(
        "The <b>AI Study Assistant / Educational Chatbot</b> successfully fulfills the project "
        "objective and all college internship submission requirements. It delivers a responsive, "
        "student-friendly blue-and-white web application where IT Diploma students can ask "
        "questions, simplify difficult concepts, generate downloadable exam notes, browse an "
        "80-record Q&amp;A dataset, and test themselves with scored multiple-choice quizzes. "
        "By combining honest offline Scikit-learn TF-IDF retrieval with optional Google Gemini "
        "Generative AI, the application remains free, transparent, secure, and genuinely useful "
        "for everyday exam preparation.",
        styles["BodyTextCustom"],
    ))

    story.append(section_bar("11. Future Enhancements", styles))
    enhancements = [
        "Support uploading student PDF lecture notes or DOCX slides for custom RAG Q&amp;A.",
        "Add voice input/output (Speech-to-Text and Text-to-Speech) for hands-free revision.",
        "Include persistent quiz progress history and weak-topic tracking using SQLite.",
        "Support multilingual explanations (e.g., English, Hindi, Marathi) for wider accessibility.",
        "Deploy publicly on Streamlit Community Cloud using encrypted Secrets Manager for optional API keys.",
    ]
    for enh in enhancements:
        story.append(Paragraph(f"• {enh}", styles["BulletCustom"]))

    story.append(section_bar("12. Mandatory Submission File Summary", styles))
    sub_rows = [
        [Paragraph("<b>Requirement</b>", styles["TableHeader"]),
         Paragraph("<b>Repository File Path</b>", styles["TableHeader"]),
         Paragraph("<b>Description</b>", styles["TableHeader"])],
        [Paragraph("1. Code File", styles["TableCell"]),
         Paragraph("app.py + src/*.py", styles["TableCell"]),
         Paragraph("Well-commented modular Streamlit app, NLP engine, Gemini helper, theme.", styles["TableCell"])],
        [Paragraph("2. Dataset", styles["TableCell"]),
         Paragraph("data/educational_dataset.csv", styles["TableCell"]),
         Paragraph("80 structured IT Diploma Q&amp;A, notes, examples, and MCQ records.", styles["TableCell"])],
        [Paragraph("3. Requirements", styles["TableCell"]),
         Paragraph("requirements.txt", styles["TableCell"]),
         Paragraph("All Python dependencies required to install and run the project.", styles["TableCell"])],
        [Paragraph("4. Project Report", styles["TableCell"]),
         Paragraph("reports/AI_Study_Assistant_Report.pdf", styles["TableCell"]),
         Paragraph("This formatted PDF report with architecture diagram and app screenshots.", styles["TableCell"])],
        [Paragraph("Documentation", styles["TableCell"]),
         Paragraph("README.md, .env.example, .gitignore", styles["TableCell"]),
         Paragraph("Beginner setup instructions, secret safety template, and GitHub guide.", styles["TableCell"])],
    ]
    story.append(styled_table(sub_rows, [1.45 * inch, 2.35 * inch, 3.1 * inch], header_bg=PRIMARY_BLUE))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"PDF Report successfully generated at: {OUTPUT_PDF}")


if __name__ == "__main__":
    generate_pdf()
