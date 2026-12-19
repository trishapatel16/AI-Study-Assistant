"""
ui_theme.py
-----------
Modern blue-and-white CSS styling and reusable HTML card components for Streamlit.
"""

import html
import streamlit as st


CUSTOM_CSS = """
<style>
/* Main page background and clean readable typography */
.stApp {
    background: linear-gradient(180deg, #F4F8FF 0%, #FFFFFF 38%, #F8FAFC 100%);
    color: #0F172A;
}

/* Sidebar blue-tinted crisp styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F2952 0%, #163A70 60%, #1E498A 100%);
    border-right: 1px solid #1E3A8A;
}
section[data-testid="stSidebar"] * {
    color: #F1F5F9 !important;
}
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stTextInput label,
section[data-testid="stSidebar"] .stCheckbox label {
    color: #E2E8F0 !important;
    font-weight: 500;
}
section[data-testid="stSidebar"] input {
    color: #0F172A !important;
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="select"] input,
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
    color: #0F172A !important;
    fill: #0F172A !important;
}
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 10px;
}
section[data-testid="stSidebar"] .stAlert {
    background: rgba(255, 255, 255, 0.12) !important;
    border: 1px solid rgba(255, 255, 255, 0.25) !important;
}

/* Primary & Secondary Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.15rem !important;
    border: 1px solid #1D4ED8 !important;
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
    color: #FFFFFF !important;
    transition: all 0.18s ease-in-out !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.18) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.28) !important;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #3B82F6 100%);
    color: #FFFFFF;
    padding: 2rem 2.2rem;
    border-radius: 18px;
    margin-bottom: 1.4rem;
    box-shadow: 0 10px 28px rgba(37, 99, 235, 0.20);
}
.hero-banner h1 {
    color: #FFFFFF !important;
    font-size: 2.05rem;
    margin: 0 0 0.45rem 0;
    font-weight: 800;
    letter-spacing: -0.02em;
}
.hero-banner p {
    color: #E0F2FE;
    font-size: 1.03rem;
    margin: 0;
    max-width: 780px;
    line-height: 1.55;
}
.hero-pill {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    border: 1px solid rgba(255, 255, 255, 0.30);
    color: #FFFFFF;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.8rem;
    letter-spacing: 0.02em;
}

/* Metric Cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.04);
    text-align: left;
    height: 100%;
}
.metric-label {
    color: #64748B;
    font-size: 0.82rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.25rem;
}
.metric-value {
    color: #1E3A8A;
    font-size: 1.85rem;
    font-weight: 800;
    line-height: 1.15;
}
.metric-sub {
    color: #2563EB;
    font-size: 0.78rem;
    margin-top: 0.2rem;
}

/* Feature Cards */
.feature-card {
    background: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-top: 4px solid #2563EB;
    border-radius: 14px;
    padding: 1.25rem 1.3rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 4px 14px rgba(30, 64, 175, 0.05);
    min-height: 148px;
}
.feature-icon {
    font-size: 1.55rem;
    margin-bottom: 0.45rem;
}
.feature-title {
    color: #1E3A8A;
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 0.35rem;
}
.feature-desc {
    color: #475569;
    font-size: 0.90rem;
    line-height: 1.48;
}

/* Content Card */
.info-card {
    background: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    margin: 0.7rem 0;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.info-card h4 {
    color: #1E3A8A;
    margin: 0 0 0.45rem 0;
    font-size: 1rem;
    font-weight: 700;
}
.info-card p {
    color: #334155;
    margin: 0;
    line-height: 1.6;
}

/* Source Badges */
.source-badge-ai {
    display: inline-block;
    background: #DBEAFE;
    color: #1E40AF;
    border: 1px solid #93C5FD;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
}
.source-badge-local {
    display: inline-block;
    background: #EFF6FF;
    color: #1E3A8A;
    border: 1px solid #BFDBFE;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.4rem;
}
.difficulty-badge {
    display: inline-block;
    background: #E0F2FE;
    color: #0369A1;
    padding: 0.15rem 0.55rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-left: 0.4rem;
}

/* Quiz Question Card */
.quiz-card {
    background: #FFFFFF;
    border: 1px solid #DBEAFE;
    border-left: 5px solid #2563EB;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin: 0.9rem 0 0.4rem 0;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.quiz-qnum {
    color: #2563EB;
    font-size: 0.80rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
.quiz-qtext {
    color: #0F172A;
    font-size: 1.03rem;
    font-weight: 600;
    margin-top: 0.25rem;
}

/* Footer */
.app-footer {
    text-align: center;
    color: #64748B;
    font-size: 0.82rem;
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid #E2E8F0;
}
</style>
"""


def inject_theme() -> None:
    """Inject the blue-and-white custom CSS theme into the Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Render a blue gradient hero banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-pill">{html.escape(badge)}</div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "") -> None:
    """Render a clean blue-accent metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_card(icon: str, title: str, description: str) -> None:
    """Render a clean feature highlight card."""
    st.markdown(
        f"""
        <div class="feature-card">
            <div class="feature-icon">{icon}</div>
            <div class="feature-title">{html.escape(title)}</div>
            <div class="feature-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_source_badge(label: str, is_ai: bool = False) -> None:
    """Show clearly whether an answer came from Live Gemini AI or Offline TF-IDF."""
    cls = "source-badge-ai" if is_ai else "source-badge-local"
    st.markdown(f'<span class="{cls}">{html.escape(label)}</span>', unsafe_allow_html=True)


def render_footer() -> None:
    """Render a clean bottom footer."""
    st.markdown(
        """
        <div class="app-footer">
            <strong>AI Study Assistant</strong> • Built with Python, Streamlit, Pandas, NumPy,
            Scikit-learn &amp; Optional Google Gemini API • IT Diploma Internship Project
        </div>
        """,
        unsafe_allow_html=True,
    )
