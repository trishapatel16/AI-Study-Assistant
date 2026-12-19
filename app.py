"""
AI Study Assistant / Educational Chatbot
----------------------------------------
A beginner-friendly Generative AI & NLP educational web application built with:
- Python & Streamlit (interactive web UI)
- Pandas & NumPy (dataset loading, filtering, analytics, quiz sampling)
- Scikit-learn (TF-IDF + Cosine Similarity offline search engine)
- Optional Google Gemini API (live Generative AI responses, notes, and quizzes)

Run locally using:
    py -3.14 -m streamlit run app.py
"""

from datetime import datetime
from typing import Dict, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.ai_service import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_GEMINI_MODEL,
    chat_with_gemini,
    explain_topic_with_gemini,
    generate_notes_with_gemini,
    generate_quiz_with_gemini,
    get_configured_api_key,
)
from src.data_loader import (
    DATASET_PATH,
    build_quiz_items,
    filter_dataset,
    get_dataset_summary,
    get_difficulties,
    get_subjects,
    load_dataset,
    parse_key_points,
)
from src.nlp_engine import EducationalSearchEngine
from src.ui_theme import (
    inject_theme,
    render_feature_card,
    render_footer,
    render_hero,
    render_metric_card,
    render_source_badge,
)

# Load environment variables from a local .env file (if one exists)
load_dotenv()

# Configure Streamlit page metadata
st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Navigation menu options
NAV_PAGES = [
    "Home Dashboard",
    "AI Educational Chatbot",
    "Topic Explanation",
    "Study Notes Generator",
    "Quiz Generator",
    "Q&A & Dataset Explorer",
]


@st.cache_data(show_spinner=False)
def cached_load_dataset() -> pd.DataFrame:
    """Load and cache the CSV dataset so page switches stay fast."""
    return load_dataset(DATASET_PATH)


@st.cache_resource(show_spinner=False)
def cached_search_engine(df: pd.DataFrame) -> EducationalSearchEngine:
    """Build and cache the Scikit-learn TF-IDF search engine."""
    return EducationalSearchEngine(df)


def init_session_state() -> None:
    """Initialize all Streamlit session state variables safely."""
    defaults = {
        "selected_page": "Home Dashboard",
        "chat_messages": [],
        "pending_chat_question": "",
        "generated_explanation": None,
        "generated_notes": None,
        "quiz_items": [],
        "quiz_submitted": False,
        "quiz_user_answers": {},
        "quiz_seed": 42,
        "quiz_meta": "",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def navigate_to(page_name: str) -> None:
    """Switch active page safely from quick-action buttons."""
    if page_name in NAV_PAGES:
        st.session_state["selected_page"] = page_name
        st.rerun()


def render_sidebar() -> Dict[str, object]:
    """Render sidebar navigation and optional Gemini AI settings."""
    st.sidebar.markdown("## 🎓 AI Study Assistant")
    st.sidebar.caption("Your IT Diploma Learning Companion")
    st.sidebar.markdown("---")

    # Navigation radio synced with session_state
    current_index = NAV_PAGES.index(st.session_state["selected_page"])
    chosen_page = st.sidebar.radio(
        "Navigate to",
        NAV_PAGES,
        index=current_index,
        key="nav_radio",
    )
    st.session_state["selected_page"] = chosen_page

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🤖 AI Engine Settings")

    use_gemini = st.sidebar.checkbox(
        "Use Live Gemini AI (Optional)",
        value=False,
        help=(
            "When unchecked, the app runs 100% offline using our CSV dataset and "
            "Scikit-learn TF-IDF search. Enable this if you have a free Gemini API key."
        ),
    )

    sidebar_api_key = ""
    selected_model = DEFAULT_GEMINI_MODEL
    if use_gemini:
        sidebar_api_key = st.sidebar.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Paste key (session only)",
            help="Never stored in source code. You can also set GEMINI_API_KEY in a local .env file.",
        )
        selected_model = st.sidebar.selectbox(
            "Gemini Model",
            AVAILABLE_GEMINI_MODELS,
            index=0,
        )

    active_api_key = get_configured_api_key(sidebar_api_key) if use_gemini else ""

    if use_gemini and active_api_key:
        st.sidebar.success("Live Gemini AI is ready.")
    elif use_gemini and not active_api_key:
        st.sidebar.warning(
            "No API key detected. Using Offline Smart Search until you add a key."
        )
    else:
        st.sidebar.info("Offline Smart Search (Dataset + TF-IDF) active.")

    with st.sidebar.expander("How to get a free Gemini API key"):
        st.markdown(
            "1. Visit [Google AI Studio](https://aistudio.google.com/)\n"
            "2. Sign in and click **Get API Key**.\n"
            "3. Paste it above or put `GEMINI_API_KEY=your_key` in a local `.env` file.\n"
            "4. **Never** upload `.env` or share your key publicly."
        )

    st.sidebar.markdown("---")
    st.sidebar.caption("College Internship Project • GenAI Category")

    return {
        "page": chosen_page,
        "use_live_ai": bool(use_gemini and active_api_key),
        "api_key": active_api_key,
        "model_name": selected_model,
    }


def format_offline_notes(row: Dict[str, object], note_length: str) -> str:
    """Format a structured Markdown study note strictly from a dataset row."""
    topic = row["topic"]
    subject = row["subject"]
    difficulty = row["difficulty"]
    key_points = parse_key_points(str(row["key_points"]))
    bullets = "\n".join(f"- {pt}" for pt in key_points)

    if note_length == "Short Revision Notes":
        return (
            f"# {topic} — Short Revision Notes\n"
            f"**Subject:** {subject} | **Level:** {difficulty}\n\n"
            f"## Quick Summary\n{row['short_notes']}\n\n"
            f"## Key Points to Remember\n{bullets}\n\n"
            f"## Quick Example\n{row['example']}\n"
        )

    return (
        f"# {topic} — Detailed Exam Notes\n"
        f"**Subject:** {subject} | **Level:** {difficulty}\n\n"
        f"## 1. Definition & Core Answer\n{row['answer']}\n\n"
        f"## 2. Simple Explanation\n{row['simple_explanation']}\n\n"
        f"## 3. Detailed Study Breakdown\n{row['detailed_notes']}\n\n"
        f"## 4. Practical Example\n{row['example']}\n\n"
        f"## 5. High-Yield Exam Points\n{bullets}\n\n"
        f"## 6. Quick Practice Question\n"
        f"**Q:** {row['question']}\n\n"
        f"**Exam Tip:** {row['short_notes']}\n"
    )


# ------------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ------------------------------------------------------------------------------
def page_home(df: pd.DataFrame, ai_cfg: Dict[str, object]) -> None:
    """Render the welcome dashboard with project intro, metrics, cards, and charts."""
    mode_label = (
        f"Live Generative AI ({ai_cfg['model_name']})"
        if ai_cfg["use_live_ai"]
        else "Offline Smart Search (Dataset + Scikit-learn TF-IDF)"
    )
    render_hero(
        badge=f"GENAI EDUCATIONAL PLATFORM  •  {mode_label.upper()}",
        title="Welcome to AI Study Assistant",
        subtitle=(
            "Your interactive learning companion for IT Diploma and computer science topics. "
            "Ask academic questions, understand tough concepts in simple English, generate "
            "exam-ready study notes, and practice multiple-choice quizzes in one clean workspace."
        ),
    )

    summary = get_dataset_summary(df)

    # Top KPI Metric Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Study Entries", str(summary["total_records"]), "Curated CSV records")
    with c2:
        render_metric_card("Subjects Covered", str(summary["total_subjects"]), "Core IT & CS areas")
    with c3:
        render_metric_card("Practice MCQs", str(summary["total_quizzes"]), "4 options + explanations")
    with c4:
        render_metric_card(
            "Avg Answer Length",
            f"{summary['avg_answer_words']} w",
            "Concise & exam-ready",
        )

    st.markdown("")
    st.markdown("### Explore Learning Features")

    features = [
        ("💬", "AI Educational Chatbot", "Ask questions in simple English and keep full chat history during your study session.", "AI Educational Chatbot", "Open Chatbot"),
        ("🧠", "Topic Explanation", "Turn difficult academic topics into easy explanations with real-life examples and bullet points.", "Topic Explanation", "Explain a Topic"),
        ("📝", "Study Notes Generator", "Create structured short revision notes or detailed exam notes and download them anytime.", "Study Notes Generator", "Generate Notes"),
        ("✅", "Quiz Generator", "Practice 4-option multiple-choice quizzes, get instant scores, and review clear explanations.", "Quiz Generator", "Start Quiz"),
        ("🔎", "Q&A & Dataset Explorer", "Browse subject-wise Q&A pairs, search keywords, and inspect or download the CSV dataset.", "Q&A & Dataset Explorer", "Explore Q&A"),
        ("🛡️", "Honest Dual-Engine Design", "Uses real Scikit-learn TF-IDF retrieval offline, plus optional Google Gemini API for live GenAI.", "Q&A & Dataset Explorer", "View Dataset"),
    ]

    row1 = st.columns(3)
    for col, feat in zip(row1, features[:3]):
        with col:
            render_feature_card(feat[0], feat[1], feat[2])
            if st.button(feat[4], key=f"home_btn_{feat[1]}", width="stretch"):
                navigate_to(feat[3])

    row2 = st.columns(3)
    for col, feat in zip(row2, features[3:]):
        with col:
            render_feature_card(feat[0], feat[1], feat[2])
            if st.button(feat[4], key=f"home_btn_{feat[1]}", width="stretch"):
                navigate_to(feat[3])

    st.markdown("---")
    st.markdown("### Dataset Coverage Overview (Powered by Pandas & NumPy)")

    chart_col1, chart_col2 = st.columns([3, 2])
    with chart_col1:
        subj_df = summary["subject_counts"].reset_index()
        subj_df.columns = ["Subject", "Topics"]
        subj_chart = (
            alt.Chart(subj_df)
            .mark_bar(color="#2563EB", cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
            .encode(
                x=alt.X("Topics:Q", title="Number of Study Records"),
                y=alt.Y("Subject:N", sort="-x", title=""),
                tooltip=["Subject", "Topics"],
            )
            .properties(height=280, title="Records by Subject")
        )
        st.altair_chart(subj_chart, width="stretch")

    with chart_col2:
        diff_df = summary["difficulty_counts"].reset_index()
        diff_df.columns = ["Difficulty", "Topics"]
        diff_chart = (
            alt.Chart(diff_df)
            .mark_arc(innerRadius=52)
            .encode(
                theta=alt.Theta("Topics:Q"),
                color=alt.Color(
                    "Difficulty:N",
                    scale=alt.Scale(
                        domain=["Beginner", "Intermediate", "Advanced"],
                        range=["#3B82F6", "#1D4ED8", "#1E3A8A"],
                    ),
                ),
                tooltip=["Difficulty", "Topics"],
            )
            .properties(height=280, title="Difficulty Distribution")
        )
        st.altair_chart(diff_chart, width="stretch")

    st.info(
        "**Academic Transparency Note:** Our `data/educational_dataset.csv` dataset is **not** used "
        "to train a neural network. Offline answers use **Scikit-learn TF-IDF + Cosine Similarity** "
        "for honest information retrieval. When you enable **Live Gemini AI** with your own API key, "
        "matching dataset rows are passed as grounding context (lightweight RAG) to Google Gemini."
    )


# ------------------------------------------------------------------------------
# PAGE 2: AI EDUCATIONAL CHATBOT
# ------------------------------------------------------------------------------
def page_chatbot(
    df: pd.DataFrame,
    engine: EducationalSearchEngine,
    ai_cfg: Dict[str, object],
) -> None:
    """Render the interactive conversational AI Study Chatbot."""
    render_hero(
        badge="INTERACTIVE TUTOR",
        title="AI Educational Chatbot",
        subtitle="Ask any academic question in simple English. Your conversation history is saved during this session.",
    )

    ctrl1, ctrl2, ctrl3 = st.columns([2, 2, 1])
    with ctrl1:
        subject_filter = st.selectbox(
            "Focus Subject (optional)",
            ["All Subjects"] + get_subjects(df),
            key="chat_subject_filter",
        )
    with ctrl2:
        simple_english = st.checkbox(
            "Simple English Explanations",
            value=True,
            key="chat_simple_english",
        )
    with ctrl3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("Clear Chat", width="stretch"):
            st.session_state["chat_messages"] = []
            st.session_state["pending_chat_question"] = ""
            st.rerun()

    # Quick beginner starter buttons
    st.caption("Quick sample questions — click one to ask immediately:")
    samples = [
        "What is the difference between list and tuple in Python?",
        "Explain Primary Key and Foreign Key simply",
        "What is the difference between TCP and UDP?",
        "How does TF-IDF work in NLP?",
    ]
    s_cols = st.columns(len(samples))
    for col, sample_q in zip(s_cols, samples):
        with col:
            if st.button(sample_q[:34] + "...", key=f"sample_{hash(sample_q)}", help=sample_q, width="stretch"):
                st.session_state["pending_chat_question"] = sample_q

    st.markdown("---")

    # Show existing conversation history
    if not st.session_state["chat_messages"]:
        with st.chat_message("assistant"):
            mode_note = (
                f"Live Gemini AI (`{ai_cfg['model_name']}`)"
                if ai_cfg["use_live_ai"]
                else "Offline Smart Search (`TF-IDF + Cosine Similarity` over 80 curated records)"
            )
            st.markdown(
                f"Hello! I am your **AI Study Assistant**.\n\n"
                f"Currently running in: **{mode_note}**.\n\n"
                "Ask me any IT, Python, SQL, Networking, OS, Web, AI, DSA, or Cybersecurity question below!"
            )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("source"):
                render_source_badge(msg["source"], is_ai=msg.get("is_ai", False))
            st.markdown(msg["content"])

    # Accept input either from chat box or a clicked sample button
    user_input = st.chat_input("Type your academic question here...")
    active_question = user_input or st.session_state.pop("pending_chat_question", "")

    if active_question and active_question.strip():
        question = active_question.strip()
        st.session_state["chat_messages"].append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.markdown(question)

        # Always retrieve top matching dataset rows (used offline OR as RAG context for Gemini)
        matches = engine.search(
            question,
            top_k=3,
            subject_filter=subject_filter,
            min_score=0.08,
        )

        with st.chat_message("assistant"):
            with st.spinner("Thinking and checking study resources..."):
                if ai_cfg["use_live_ai"]:
                    ok, reply = chat_with_gemini(
                        question=question,
                        chat_history=st.session_state["chat_messages"][:-1],
                        context_rows=matches,
                        api_key=str(ai_cfg["api_key"]),
                        model_name=str(ai_cfg["model_name"]),
                        simple_english=simple_english,
                    )
                    if ok:
                        badge = f"Generative AI • {ai_cfg['model_name']}"
                        render_source_badge(badge, is_ai=True)
                        st.markdown(reply)
                        st.session_state["chat_messages"].append(
                            {"role": "assistant", "content": reply, "source": badge, "is_ai": True}
                        )
                    else:
                        st.error(reply)
                        if matches:
                            top = matches[0]
                            fallback_text = _build_offline_chat_reply(top, matches[1:], simple_english)
                            badge = f"Fallback Offline Search • TF-IDF Match {top['similarity_pct']}%"
                            render_source_badge(badge, is_ai=False)
                            st.markdown(fallback_text)
                            st.session_state["chat_messages"].append(
                                {
                                    "role": "assistant",
                                    "content": fallback_text,
                                    "source": badge,
                                    "is_ai": False,
                                }
                            )
                        else:
                            st.session_state["chat_messages"].append(
                                {"role": "assistant", "content": f"Error: {reply}", "source": "API Error", "is_ai": False}
                            )
                else:
                    if matches:
                        top = matches[0]
                        reply_text = _build_offline_chat_reply(top, matches[1:], simple_english)
                        badge = f"Offline Smart Search • TF-IDF Match {top['similarity_pct']}%"
                        render_source_badge(badge, is_ai=False)
                        st.markdown(reply_text)
                        st.session_state["chat_messages"].append(
                            {
                                "role": "assistant",
                                "content": reply_text,
                                "source": badge,
                                "is_ai": False,
                            }
                        )
                    else:
                        no_match = (
                            "I could not find a strong match for that question inside the local CSV dataset "
                            "(80 IT & CS records).\n\n"
                            "**What you can try:**\n"
                            "- Rephrase using keywords like `Python`, `SQL`, `OSI`, `Deadlock`, `BFS`, `TF-IDF`, or `Phishing`.\n"
                            "- Browse available topics in **Q&A & Dataset Explorer**.\n"
                            "- Enable **Live Gemini AI** in the sidebar with your free API key to answer *any* question!"
                        )
                        badge = "Offline Smart Search • No Strong Match"
                        render_source_badge(badge, is_ai=False)
                        st.markdown(no_match)
                        st.session_state["chat_messages"].append(
                            {"role": "assistant", "content": no_match, "source": badge, "is_ai": False}
                        )


def _build_offline_chat_reply(
    top: Dict[str, object],
    others: List[Dict[str, object]],
    simple_english: bool,
) -> str:
    """Format a helpful, transparent answer from the top TF-IDF matched dataset row."""
    main_body = top["simple_explanation"] if simple_english else top["answer"]
    secondary = top["answer"] if simple_english else top["simple_explanation"]
    secondary_title = "Academic Definition" if simple_english else "In Simple Words"

    points = parse_key_points(str(top["key_points"]))
    bullets = "\n".join(f"- {pt}" for pt in points[:4])

    reply = (
        f"**{top['topic']}** *(Subject: {top['subject']} • Level: {top['difficulty']})*\n\n"
        f"{main_body}\n\n"
        f"**{secondary_title}:** {secondary}\n\n"
        f"**Example:** {top['example']}\n\n"
        f"**Key Points:**\n{bullets}"
    )
    if others:
        related = ", ".join(f"`{m['topic']}`" for m in others)
        reply += f"\n\n*Related topics you might explore:* {related}"
    return reply


# ------------------------------------------------------------------------------
# PAGE 3: TOPIC EXPLANATION
# ------------------------------------------------------------------------------
def page_topic_explanation(
    df: pd.DataFrame,
    engine: EducationalSearchEngine,
    ai_cfg: Dict[str, object],
) -> None:
    """Explain any concept simply with real-world examples and key exam points."""
    render_hero(
        badge="CONCEPT SIMPLIFIER",
        title="Topic Explanation",
        subtitle="Enter a topic or pick from the curated syllabus to get a clear explanation, example, and exam points.",
    )

    col_left, col_right = st.columns([2, 1])
    with col_left:
        typed_topic = st.text_input(
            "Enter any educational topic",
            placeholder="e.g., Normalization, Deadlock, Binary Search, Generative AI...",
        )
    with col_right:
        level = st.selectbox(
            "Explanation Level",
            ["Simple Beginner", "Exam-Ready Standard", "Detailed Deep Dive"],
        )

    pick_col1, pick_col2 = st.columns(2)
    with pick_col1:
        chosen_subject = st.selectbox(
            "Or filter by Subject",
            ["All Subjects"] + get_subjects(df),
            key="explain_subj",
        )
    with pick_col2:
        topic_options = filter_dataset(df, subject=chosen_subject)["topic"].tolist()
        picked_topic = st.selectbox(
            "Quick-pick a dataset topic",
            ["(None)"] + topic_options,
            key="explain_pick",
        )

    active_topic = typed_topic.strip() if typed_topic.strip() else (
        "" if picked_topic == "(None)" else picked_topic
    )

    if st.button("Explain Topic", width="content"):
        if not active_topic:
            st.warning("Please enter a topic name or pick one from the dropdown.")
        else:
            matches = engine.search(active_topic, top_k=2, subject_filter=chosen_subject, min_score=0.10)
            with st.spinner("Preparing a clear explanation..."):
                if ai_cfg["use_live_ai"]:
                    ok, text = explain_topic_with_gemini(
                        topic=active_topic,
                        level=level,
                        context_rows=matches,
                        api_key=str(ai_cfg["api_key"]),
                        model_name=str(ai_cfg["model_name"]),
                    )
                    if ok:
                        st.session_state["generated_explanation"] = {
                            "type": "ai",
                            "topic": active_topic,
                            "level": level,
                            "text": text,
                            "badge": f"Generative AI • {ai_cfg['model_name']}",
                        }
                    else:
                        st.error(text)
                        st.session_state["generated_explanation"] = None
                else:
                    best = engine.find_exact_or_best_topic(active_topic, subject_filter=chosen_subject)
                    if best:
                        related = engine.get_related_topics(str(best["topic"]), top_k=3)
                        st.session_state["generated_explanation"] = {
                            "type": "local",
                            "row": best,
                            "level": level,
                            "related": related,
                            "badge": f"Offline Smart Search • TF-IDF Match {best['similarity_pct']}%",
                        }
                    else:
                        st.warning(
                            f"No close match found for '{active_topic}' in the local CSV dataset. "
                            "Try picking a topic from the dropdown or enable Live Gemini AI in the sidebar."
                        )
                        st.session_state["generated_explanation"] = None

    exp = st.session_state.get("generated_explanation")
    if exp:
        st.markdown("---")
        render_source_badge(exp["badge"], is_ai=(exp["type"] == "ai"))
        if exp["type"] == "ai":
            st.markdown(f"## {exp['topic']} ({exp['level']})")
            st.markdown(exp["text"])
        else:
            row = exp["row"]
            st.markdown(f"## {row['topic']}  `{row['subject']}`  `{row['difficulty']}`")

            c1, c2 = st.columns(2)
            with c1:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4>💡 Simple Explanation</h4>
                        <p>{row['simple_explanation']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <h4>📘 Textbook Definition</h4>
                        <p>{row['answer']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### 🧪 Example")
            st.code(str(row["example"]), language="text")

            st.markdown("#### ⭐ Important Points for Exams")
            for point in parse_key_points(str(row["key_points"])):
                st.markdown(f"- {point}")

            if exp["level"] == "Detailed Deep Dive":
                with st.expander("Read Full Detailed Breakdown", expanded=True):
                    st.text(str(row["detailed_notes"]))

            if exp.get("related"):
                st.markdown("#### 🔗 Related Topics to Study Next")
                rel_cols = st.columns(len(exp["related"]))
                for rcol, rel in zip(rel_cols, exp["related"]):
                    with rcol:
                        st.info(f"**{rel['topic']}**\n\n{rel['subject']} ({rel['difficulty']})")


# ------------------------------------------------------------------------------
# PAGE 4: STUDY NOTES GENERATOR
# ------------------------------------------------------------------------------
def page_study_notes(
    df: pd.DataFrame,
    engine: EducationalSearchEngine,
    ai_cfg: Dict[str, object],
) -> None:
    """Generate short or detailed exam-ready study notes with download buttons."""
    render_hero(
        badge="EXAM PREPARATION",
        title="Study Notes Generator",
        subtitle="Create clean, structured short revision notes or detailed exam notes ready to download and revise.",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        custom_topic = st.text_input(
            "Enter topic or subject for notes",
            placeholder="e.g., ACID Properties, Stack (LIFO), SQL Injection, Recursion...",
        )
    with c2:
        note_length = st.radio(
            "Note Length",
            ["Short Revision Notes", "Detailed Exam Notes"],
            horizontal=False,
        )

    p1, p2 = st.columns(2)
    with p1:
        subj_filter = st.selectbox(
            "Filter dataset subjects",
            ["All Subjects"] + get_subjects(df),
            key="notes_subj",
        )
    with p2:
        all_topics = filter_dataset(df, subject=subj_filter)["topic"].tolist()
        picked = st.selectbox(
            "Or choose a dataset topic",
            ["(None)"] + all_topics,
            key="notes_pick",
        )

    target_topic = custom_topic.strip() if custom_topic.strip() else (
        "" if picked == "(None)" else picked
    )

    if st.button("Generate Study Notes"):
        if not target_topic:
            st.warning("Please enter a topic or select one from the list.")
        else:
            matches = engine.search(target_topic, top_k=2, subject_filter=subj_filter, min_score=0.10)
            with st.spinner("Organizing your study notes..."):
                if ai_cfg["use_live_ai"]:
                    ok, notes_md = generate_notes_with_gemini(
                        topic=target_topic,
                        note_length=note_length,
                        context_rows=matches,
                        api_key=str(ai_cfg["api_key"]),
                        model_name=str(ai_cfg["model_name"]),
                    )
                    if ok:
                        st.session_state["generated_notes"] = {
                            "topic": target_topic,
                            "length": note_length,
                            "content": notes_md,
                            "badge": f"Generative AI • {ai_cfg['model_name']}",
                            "is_ai": True,
                        }
                    else:
                        st.error(notes_md)
                        st.session_state["generated_notes"] = None
                else:
                    best = engine.find_exact_or_best_topic(target_topic, subject_filter=subj_filter)
                    if best:
                        notes_md = format_offline_notes(best, note_length)
                        st.session_state["generated_notes"] = {
                            "topic": str(best["topic"]),
                            "length": note_length,
                            "content": notes_md,
                            "badge": f"Offline Study Notes • TF-IDF Match {best['similarity_pct']}%",
                            "is_ai": False,
                        }
                    else:
                        st.warning(
                            f"Could not find notes for '{target_topic}' in the local CSV dataset. "
                            "Select a topic from the dropdown or enable Live Gemini AI."
                        )
                        st.session_state["generated_notes"] = None

    notes = st.session_state.get("generated_notes")
    if notes:
        st.markdown("---")
        render_source_badge(notes["badge"], is_ai=notes["is_ai"])
        st.markdown(notes["content"])

        safe_name = "".join(ch if ch.isalnum() else "_" for ch in notes["topic"]).strip("_").lower()
        timestamp = datetime.now().strftime("%Y%m%d")

        d1, d2, _ = st.columns([1, 1, 2])
        with d1:
            st.download_button(
                "Download Notes (.md)",
                data=notes["content"],
                file_name=f"{safe_name}_notes_{timestamp}.md",
                mime="text/markdown",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Download Notes (.txt)",
                data=notes["content"],
                file_name=f"{safe_name}_notes_{timestamp}.txt",
                mime="text/plain",
                width="stretch",
            )


# ------------------------------------------------------------------------------
# PAGE 5: QUIZ GENERATOR
# ------------------------------------------------------------------------------
def page_quiz_generator(
    df: pd.DataFrame,
    engine: EducationalSearchEngine,
    ai_cfg: Dict[str, object],
) -> None:
    """Generate interactive multiple-choice quizzes with scoring and explanations."""
    render_hero(
        badge="SELF-ASSESSMENT",
        title="Quiz Generator",
        subtitle="Test your knowledge with 4-option MCQs, instant score calculation, and step-by-step explanations.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        quiz_subject = st.selectbox(
            "Select Subject",
            ["All Subjects"] + get_subjects(df),
            key="quiz_subj",
        )
    with c2:
        quiz_diff = st.selectbox(
            "Select Difficulty",
            ["All Levels"] + get_difficulties(df),
            key="quiz_diff",
        )
    with c3:
        num_q = st.slider("Number of Questions", min_value=3, max_value=10, value=5)

    custom_quiz_topic = ""
    if ai_cfg["use_live_ai"]:
        custom_quiz_topic = st.text_input(
            "Optional Custom Topic (Gemini AI mode only)",
            placeholder="Leave blank to quiz on the selected subject, or enter e.g. 'Python Loops'",
        )

    b1, b2, _ = st.columns([1, 1, 2])
    with b1:
        gen_clicked = st.button("Generate New Quiz", width="stretch")
    with b2:
        reset_clicked = st.button("Reset Quiz", width="stretch")

    if reset_clicked:
        st.session_state["quiz_items"] = []
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_user_answers"] = {}
        st.session_state["quiz_meta"] = ""
        st.rerun()

    if gen_clicked:
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_user_answers"] = {}
        st.session_state["quiz_seed"] = int(st.session_state["quiz_seed"]) + 1

        if ai_cfg["use_live_ai"]:
            target = custom_quiz_topic.strip() or quiz_subject
            ctx = engine.search(target, top_k=3, min_score=0.05)
            with st.spinner(f"Generating {num_q} MCQs with Gemini AI..."):
                ok, items, err = generate_quiz_with_gemini(
                    topic_or_subject=target,
                    num_questions=num_q,
                    difficulty=quiz_diff if quiz_diff != "All Levels" else "Mixed",
                    context_rows=ctx,
                    api_key=str(ai_cfg["api_key"]),
                    model_name=str(ai_cfg["model_name"]),
                )
            if ok:
                st.session_state["quiz_items"] = items
                st.session_state["quiz_meta"] = f"Generative AI • {ai_cfg['model_name']}"
            else:
                st.error(err)
                st.info("Loading questions from our offline dataset quiz bank instead.")
                items = build_quiz_items(
                    df,
                    subject=quiz_subject,
                    difficulty=quiz_diff,
                    num_questions=num_q,
                    seed=int(st.session_state["quiz_seed"]),
                )
                st.session_state["quiz_items"] = items
                st.session_state["quiz_meta"] = "Offline Quiz Bank • Curated CSV Dataset"
        else:
            items = build_quiz_items(
                df,
                subject=quiz_subject,
                difficulty=quiz_diff,
                num_questions=num_q,
                seed=int(st.session_state["quiz_seed"]),
            )
            if not items:
                st.warning("No quiz questions matched those exact filters. Try selecting 'All Levels'.")
            st.session_state["quiz_items"] = items
            st.session_state["quiz_meta"] = "Offline Quiz Bank • Curated CSV Dataset"

    quiz_items: List[Dict[str, object]] = st.session_state.get("quiz_items", [])
    if not quiz_items:
        st.info("Choose your subject, difficulty, and number of questions, then click **Generate New Quiz**.")
        return

    st.markdown("---")
    render_source_badge(
        st.session_state.get("quiz_meta", "Offline Quiz Bank"),
        is_ai=str(st.session_state.get("quiz_meta", "")).startswith("Generative AI"),
    )

    with st.form("quiz_submission_form"):
        selected_answers: Dict[int, str] = {}
        for idx, q in enumerate(quiz_items, start=1):
            st.markdown(
                f"""
                <div class="quiz-card">
                    <div class="quiz-qnum">Question {idx} of {len(quiz_items)} • {q['subject']} • {q['difficulty']}</div>
                    <div class="quiz-qtext">{q['question']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            options_map: Dict[str, str] = q["options"]  # type: ignore[assignment]
            labels = [f"{letter}. {options_map[letter]}" for letter in ("A", "B", "C", "D")]
            choice_label = st.radio(
                f"Select answer for Question {idx}",
                labels,
                index=None,
                key=f"quiz_q_{st.session_state['quiz_seed']}_{idx}",
                label_visibility="collapsed",
            )
            if choice_label:
                selected_answers[idx] = choice_label[0]

        submitted = st.form_submit_button("Submit Quiz & Check Score")
        if submitted:
            st.session_state["quiz_user_answers"] = selected_answers
            st.session_state["quiz_submitted"] = True

    if st.session_state.get("quiz_submitted"):
        user_answers = st.session_state.get("quiz_user_answers", {})
        total = len(quiz_items)
        correct_flags = [
            1 if user_answers.get(idx) == q["correct_option"] else 0
            for idx, q in enumerate(quiz_items, start=1)
        ]
        score = int(np.sum(correct_flags))
        percentage = round((score / total) * 100, 1) if total else 0.0
        unanswered = sum(1 for idx in range(1, total + 1) if idx not in user_answers)

        st.markdown("### 📊 Your Quiz Results")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            render_metric_card("Score", f"{score} / {total}", "Correct answers")
        with rc2:
            render_metric_card("Percentage", f"{percentage}%", "Overall accuracy")
        with rc3:
            grade = (
                "Excellent! 🌟" if percentage >= 80 else
                "Good Job! 👍" if percentage >= 60 else
                "Keep Practicing! 💪"
            )
            render_metric_card("Performance", grade, f"Unanswered: {unanswered}")

        st.progress(percentage / 100.0)

        st.markdown("### Answer Key & Explanations")
        for idx, q in enumerate(quiz_items, start=1):
            chosen = user_answers.get(idx)
            correct = str(q["correct_option"])
            opts: Dict[str, str] = q["options"]  # type: ignore[assignment]
            correct_text = f"{correct}. {opts[correct]}"

            if chosen == correct:
                st.success(
                    f"**Q{idx} — Correct!** Your answer: `{correct_text}`\n\n"
                    f"**Explanation:** {q['explanation']}"
                )
            else:
                chosen_text = f"{chosen}. {opts[chosen]}" if chosen in opts else "No answer selected"
                st.error(
                    f"**Q{idx} — Incorrect.** Your answer: `{chosen_text}` | "
                    f"Correct answer: **`{correct_text}`**\n\n"
                    f"**Explanation:** {q['explanation']}"
                )


# ------------------------------------------------------------------------------
# PAGE 6: Q&A & DATASET EXPLORER
# ------------------------------------------------------------------------------
def page_qa_explorer(df: pd.DataFrame) -> None:
    """Browse academic Q&As across subjects and explore/download the CSV dataset."""
    render_hero(
        badge="ACADEMIC Q&A BANK",
        title="Q&A & Dataset Explorer",
        subtitle="Filter subject-wise questions and answers, inspect our educational CSV dataset, and view Pandas analytics.",
    )

    f1, f2, f3 = st.columns([2, 1, 1])
    with f1:
        keyword = st.text_input("Search questions, topics, or answers", placeholder="e.g., SQL, memory, encryption...")
    with f2:
        subject = st.selectbox("Subject", ["All Subjects"] + get_subjects(df), key="qa_subj")
    with f3:
        difficulty = st.selectbox("Difficulty", ["All Levels"] + get_difficulties(df), key="qa_diff")

    filtered = filter_dataset(df, subject=subject, difficulty=difficulty, keyword=keyword)
    st.caption(f"Showing **{len(filtered)}** of **{len(df)}** study records.")

    tab_qa, tab_table = st.tabs(["📖 Academic Q&A Cards", "🗂️ Full Dataset Table (CSV)"])

    with tab_qa:
        if filtered.empty:
            st.warning("No matching Q&A records found. Try clearing your keyword or filters.")
        else:
            for _, row in filtered.iterrows():
                header = f"{row['subject']}  •  {row['topic']}  ({row['difficulty']})"
                with st.expander(header):
                    st.markdown(f"**Question:** {row['question']}")
                    st.markdown(f"**Answer:** {row['answer']}")
                    st.markdown(f"**In Simple Words:** {row['simple_explanation']}")
                    st.markdown(f"**Example:** `{row['example']}`")
                    st.markdown("**Key Points:**")
                    for pt in parse_key_points(str(row["key_points"])):
                        st.markdown(f"- {pt}")

    with tab_table:
        display_cols = ["id", "subject", "topic", "difficulty", "question", "answer", "correct_option"]
        st.dataframe(filtered[display_cols], width="stretch", hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Dataset (educational_dataset.csv)",
            data=csv_bytes,
            file_name="educational_dataset.csv",
            mime="text/csv",
        )


# ------------------------------------------------------------------------------
# MAIN APPLICATION ENTRY POINT
# ------------------------------------------------------------------------------
def main() -> None:
    inject_theme()
    init_session_state()

    try:
        df = cached_load_dataset()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Dataset Loading Error: {exc}")
        st.info("Please verify that `data/educational_dataset.csv` is present in the project folder.")
        st.stop()

    engine = cached_search_engine(df)
    ai_cfg = render_sidebar()

    page = ai_cfg["page"]
    if page == "Home Dashboard":
        page_home(df, ai_cfg)
    elif page == "AI Educational Chatbot":
        page_chatbot(df, engine, ai_cfg)
    elif page == "Topic Explanation":
        page_topic_explanation(df, engine, ai_cfg)
    elif page == "Study Notes Generator":
        page_study_notes(df, engine, ai_cfg)
    elif page == "Quiz Generator":
        page_quiz_generator(df, engine, ai_cfg)
    elif page == "Q&A & Dataset Explorer":
        page_qa_explorer(df)

    render_footer()


if __name__ == "__main__":
    main()
