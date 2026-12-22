import html
import time
import logging
import math
import re
from urllib.parse import urlsplit

import streamlit as st


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="BeeMachine AI",
    page_icon="🐝",
    layout="wide",
    initial_sidebar_state="expanded",
)


try:
    from backend import generate_response, THRESHOLD, MAX_RETRIES, DAILY_LIMIT, SERP_KEY
except Exception as e:
    st.error("Unable to initialize BeeMachine AI.")
    st.exception(e)
    st.stop()

logger = logging.getLogger(__name__)

# ============================================================
# CUSTOM CSS
# ============================================================

st.html(
    """
    <style>
        /* ==================================================
           GLOBAL
        ================================================== */

        :root {
            --bg-main: #f8fafc;
            --bg-card: rgba(255, 255, 255, 0.88);
            --bg-card-solid: #ffffff;
            --text-main: #172033;
            --text-secondary: #64748b;
            --border: rgba(226, 232, 240, 0.92);
            --amber: #f59e0b;
            --amber-dark: #b45309;
            --amber-soft: #fff7df;
            --green: #16a34a;
            --blue: #2563eb;
            --purple: #7c3aed;
            --red: #dc2626;
            --shadow-sm: 0 7px 24px rgba(15, 23, 42, 0.055);
            --shadow-lg: 0 22px 60px rgba(15, 23, 42, 0.10);
        }

        html,
        body,
        [class*="css"] {
            font-family:
                Inter,
                ui-sans-serif,
                system-ui,
                -apple-system,
                BlinkMacSystemFont,
                "Segoe UI",
                sans-serif;
        }

        .stApp {
            color: var(--text-main);
            background:
                radial-gradient(
                    circle at 90% 3%,
                    rgba(245, 158, 11, 0.13),
                    transparent 25%
                ),
                radial-gradient(
                    circle at 18% 75%,
                    rgba(59, 130, 246, 0.05),
                    transparent 28%
                ),
                linear-gradient(
                    180deg,
                    #fffdf8 0%,
                    #ffffff 35%,
                    #f8fafc 100%
                );
        }

        .block-container {
            max-width: 1240px;
            padding-top: 1.45rem;
            padding-bottom: 8rem;
        }

        #MainMenu {
            visibility: hidden;
        }

        footer {
            visibility: hidden;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }

        /* ==================================================
           TOP NAV
        ================================================== */

        .top-nav {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: 1rem;
            padding: 0.65rem 0.1rem;
        }

        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .brand-icon {
            display: flex;
            width: 2.65rem;
            height: 2.65rem;
            align-items: center;
            justify-content: center;
            border: 1px solid rgba(245, 158, 11, 0.26);
            border-radius: 14px;
            background: linear-gradient(145deg, #fff8df, #ffffff);
            box-shadow: var(--shadow-sm);
            font-size: 1.35rem;
        }

        .brand-title {
            color: var(--text-main);
            font-size: 1rem;
            font-weight: 850;
            letter-spacing: -0.02em;
        }

        .brand-subtitle {
            margin-top: 0.05rem;
            color: var(--text-secondary);
            font-size: 0.72rem;
        }

        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.42rem 0.7rem;
            border: 1px solid #bbf7d0;
            border-radius: 999px;
            background: rgba(240, 253, 244, 0.88);
            color: #15803d;
            font-size: 0.74rem;
            font-weight: 750;
        }

        .status-dot {
            width: 0.48rem;
            height: 0.48rem;
            border-radius: 50%;
            background: #22c55e;
            box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.11);
        }

        /* ==================================================
           HERO
        ================================================== */

        .hero {
            position: relative;
            overflow: hidden;
            margin-bottom: 1.25rem;
            padding: 2.35rem 2.5rem;
            border: 1px solid var(--border);
            border-radius: 28px;
            background:
                linear-gradient(
                    135deg,
                    rgba(255, 255, 255, 0.97),
                    rgba(255, 249, 229, 0.95)
                );
            box-shadow: var(--shadow-lg);
            backdrop-filter: blur(20px);
        }

        .hero::before {
            content: "";
            position: absolute;
            width: 330px;
            height: 330px;
            right: -115px;
            top: -145px;
            border-radius: 50%;
            background: rgba(245, 158, 11, 0.13);
        }

        .hero::after {
            content: "🐝";
            position: absolute;
            right: 2.8rem;
            top: 50%;
            transform: translateY(-50%) rotate(-9deg);
            font-size: 7rem;
            opacity: 0.10;
        }

        .hero-content {
            position: relative;
            z-index: 2;
            max-width: 850px;
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            margin-bottom: 1rem;
            padding: 0.42rem 0.78rem;
            border: 1px solid rgba(245, 158, 11, 0.28);
            border-radius: 999px;
            background: rgba(254, 243, 199, 0.72);
            color: #92400e;
            font-size: 0.76rem;
            font-weight: 850;
            letter-spacing: 0.07em;
            text-transform: uppercase;
        }

        .hero-title {
            max-width: 800px;
            margin: 0;
            color: var(--text-main);
            font-size: clamp(2.25rem, 5vw, 4rem);
            font-weight: 900;
            line-height: 1.02;
            letter-spacing: -0.052em;
        }

        .hero-title span {
            color: var(--amber-dark);
        }

        .hero-subtitle {
            max-width: 790px;
            margin: 1rem 0 0;
            color: #5e6b7c;
            font-size: 1.03rem;
            line-height: 1.72;
        }

        .hero-capabilities {
            display: flex;
            flex-wrap: wrap;
            gap: 0.56rem;
            margin-top: 1.3rem;
        }

        .capability-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.4rem 0.72rem;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.92);
            color: #475569;
            font-size: 0.75rem;
            font-weight: 720;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.035);
        }

        /* ==================================================
           METRIC CARDS
        ================================================== */

        .metric-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-bottom: 1.2rem;
        }

        .metric-card {
            padding: 0.9rem 1rem;
            border: 1px solid var(--border);
            border-radius: 17px;
            background: rgba(255, 255, 255, 0.80);
            box-shadow: var(--shadow-sm);
            backdrop-filter: blur(18px);
        }

        .metric-label {
            color: #94a3b8;
            font-size: 0.67rem;
            font-weight: 800;
            letter-spacing: 0.07em;
            text-transform: uppercase;
        }

        .metric-value {
            margin-top: 0.26rem;
            color: #263247;
            font-size: 0.9rem;
            font-weight: 820;
        }

        /* ==================================================
           SECTION HEADERS
        ================================================== */

        .section-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin: 1.35rem 0 0.72rem;
        }

        .section-title {
            color: #475569;
            font-size: 0.76rem;
            font-weight: 850;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }

        .section-caption {
            color: #94a3b8;
            font-size: 0.72rem;
        }

        /* ==================================================
           QUICK ACTIONS
        ================================================== */

        .stButton > button {
            min-height: 3rem;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            background: rgba(255, 255, 255, 0.94);
            color: #334155;
            font-weight: 720;
            box-shadow: 0 5px 16px rgba(15, 23, 42, 0.04);
            transition:
                transform 0.2s ease,
                border-color 0.2s ease,
                box-shadow 0.2s ease,
                color 0.2s ease;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            border-color: #f59e0b;
            color: #b45309;
            box-shadow: 0 10px 22px rgba(245, 158, 11, 0.13);
        }

        /* ==================================================
           EMPTY STATE
        ================================================== */

        .empty-panel {
            padding: 2rem 1.5rem;
            border: 1px dashed #d5dce7;
            border-radius: 22px;
            background: rgba(255, 255, 255, 0.68);
            text-align: center;
            backdrop-filter: blur(16px);
        }

        .empty-icon {
            margin-bottom: 0.6rem;
            font-size: 2.6rem;
        }

        .empty-title {
            color: #29354a;
            font-size: 1.12rem;
            font-weight: 820;
        }

        .empty-text {
            max-width: 600px;
            margin: 0.38rem auto 0;
            color: #718096;
            font-size: 0.89rem;
            line-height: 1.65;
        }

        /* ==================================================
           CHAT
        ================================================== */

        [data-testid="stChatMessage"] {
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
            border: 1px solid var(--border);
            border-radius: 19px;
            background: rgba(255, 255, 255, 0.93);
            box-shadow: var(--shadow-sm);
            backdrop-filter: blur(18px);
        }



        [data-testid="stChatMessageContent"] {
            color: #29354a;
            font-size: 0.98rem;
            line-height: 1.73;
        }

        [data-testid="stChatMessageContent"] p {
            margin-bottom: 0.5rem;
        }

        /* ==================================================
           ANSWER METADATA
        ================================================== */

        .answer-meta {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.5rem;
            margin-top: 0.8rem;
            padding-top: 0.75rem;
            border-top: 1px solid #edf0f4;
        }

        .meta-item {
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.3rem 0.58rem;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            background: #f8fafc;
            color: #64748b;
            font-size: 0.69rem;
            font-weight: 720;
        }

        .source-small-db {
            border-color: #bfdbfe;
            background: #eff6ff;
            color: #1d4ed8;
        }

        .source-large-db {
            border-color: #ddd6fe;
            background: #f5f3ff;
            color: #6d28d9;
        }

        .source-wiki {
            border-color: #cbd5e1;
            background: #f8fafc;
            color: #334155;
        }

        .source-google {
            border-color: #fecaca;
            background: #fef2f2;
            color: #b91c1c;
        }

        .source-greeting {
            border-color: #bbf7d0;
            background: #f0fdf4;
            color: #15803d;
        }

        .source-error {
            border-color: #fecaca;
            background: #fef2f2;
            color: #b91c1c;
        }

        /* ==================================================
           RETRIEVAL PIPELINE
        ================================================== */

        .pipeline-card {
            margin-top: 0.75rem;
            padding: 0.85rem;
            border: 1px solid #e7ebf0;
            border-radius: 15px;
            background: rgba(248, 250, 252, 0.82);
        }

        .pipeline-heading {
            margin-bottom: 0.6rem;
            color: #64748b;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.065em;
            text-transform: uppercase;
        }

        .pipeline-track {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.35rem;
        }

        .pipeline-node {
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            padding: 0.31rem 0.57rem;
            border: 1px solid #e2e8f0;
            border-radius: 999px;
            background: white;
            color: #94a3b8;
            font-size: 0.68rem;
            font-weight: 720;
        }

        .pipeline-node.active {
            border-color: #fcd34d;
            background: #fffbeb;
            color: #a16207;
        }

        .pipeline-node.success {
            border-color: #bbf7d0;
            background: #f0fdf4;
            color: #15803d;
        }

        .pipeline-arrow {
            color: #cbd5e1;
            font-size: 0.7rem;
        }

        /* ==================================================
           CHAT INPUT
        ================================================== */

        [data-testid="stChatInput"] {
            border: 1px solid #d7dee8;
            border-radius: 19px;
            background: rgba(255, 255, 255, 0.98);
            box-shadow: 0 14px 42px rgba(15, 23, 42, 0.14);
        }

        [data-testid="stChatInput"] textarea {
            min-height: 3.5rem;
            color: #273244;
            font-size: 0.96rem;
        }

        [data-testid="stChatInput"] button {
            border-radius: 13px;
            background: #f59e0b;
            color: white;
        }

        /* ==================================================
           SIDEBAR
        ================================================== */

        [data-testid="stSidebar"] {
            border-right: 1px solid #edf0f4;
            background:
                linear-gradient(
                    180deg,
                    #fff9eb 0%,
                    #ffffff 38%,
                    #f8fafc 100%
                );
        }

        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        .sidebar-profile {
            margin-bottom: 1.1rem;
            padding: 1rem;
            border: 1px solid #fde7b0;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.91);
            box-shadow: var(--shadow-sm);
        }

        .sidebar-profile-title {
            color: #1e293b;
            font-size: 0.98rem;
            font-weight: 850;
        }

        .sidebar-profile-text {
            margin-top: 0.38rem;
            color: #64748b;
            font-size: 0.76rem;
            line-height: 1.55;
        }

        .sidebar-section-title {
            margin: 1rem 0 0.55rem;
            color: #64748b;
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .sidebar-source {
            display: flex;
            align-items: flex-start;
            gap: 0.6rem;
            margin-bottom: 0.43rem;
            padding: 0.63rem;
            border: 1px solid #edf0f4;
            border-radius: 13px;
            background: rgba(255, 255, 255, 0.87);
        }

        .sidebar-source-icon {
            display: flex;
            min-width: 1.7rem;
            height: 1.7rem;
            align-items: center;
            justify-content: center;
            border-radius: 9px;
            background: #fff7df;
            font-size: 0.83rem;
        }

        .sidebar-source-title {
            color: #334155;
            font-size: 0.76rem;
            font-weight: 800;
        }

        .sidebar-source-text {
            margin-top: 0.1rem;
            color: #8491a3;
            font-size: 0.66rem;
            line-height: 1.35;
        }

        /* ==================================================
           RESPONSIVE
        ================================================== */

        @media (max-width: 900px) {
            .metric-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 700px) {
            .block-container {
                padding-top: 0.8rem;
                padding-left: 0.8rem;
                padding-right: 0.8rem;
            }

            .hero {
                padding: 1.55rem;
                border-radius: 21px;
            }

            .hero::after {
                display: none;
            }

            .metric-grid {
                grid-template-columns: 1fr;
            }


            .status-pill {
                display: none;
            }
        }

        /* Refined original response card */
        [data-testid="stChatMessage"] {padding: 1.35rem 1.4rem; border-radius: 24px; margin-bottom: 1.1rem; background: #fff;}
        [data-testid="stChatMessageContent"] {min-width: 0;}
        [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] p {font-size: 1.04rem; line-height: 1.85; color: #29354a;}
        .answer-meta {gap: .6rem; padding-top: 1rem; margin-top: .8rem;}
        .meta-item {font-size: .79rem; padding: .43rem .76rem;}
        .pipeline-card {padding: 1.15rem; margin-top: 1rem; border-radius: 19px; background: #f6f8fa;}
        .pipeline-heading {font-size: .78rem; margin-bottom: .85rem;}
        .pipeline-node {font-size: .76rem; padding: .48rem .72rem;}
        .pipeline-node.failed {color: #b91c1c; border-color: #fecaca; background: #fef2f2;}
        .path-legend {display:flex; flex-wrap:wrap; gap: 1rem; margin-top:.8rem; font-size:.69rem; color:#64748b;}
        .path-legend span:first-child {color:#15803d;} .path-legend span:nth-child(2) {color:#a16207;}
        .reference-card {display:flex; gap:.8rem; align-items:flex-start; border:1px solid #e2e8f0; border-radius:12px; padding:.85rem; margin-bottom:.5rem; background:#fff; overflow-wrap:anywhere;}
        .ref-index {font-weight:700; color:#64748b; font-size:.8rem; padding:.2rem .4rem; background:#f1f5f9; border-radius:6px;}
        .ref-title {font-weight:600; color:#334155; font-size:.9rem; margin-bottom:.25rem;}
        .reference-card a {font-size:.8rem; color:#2563eb; text-decoration:none;}
        .ref-body {flex:1; min-width:0;}
        .ref-qa {white-space:pre-wrap; font-size:.9rem; line-height:1.65; color:#334155; margin-bottom:.55rem;}
        .ref-source {border-top:1px solid #e2e8f0; padding-top:.5rem; margin-top:.5rem; font-size:.8rem; color:#64748b;}
        .ref-note {font-size:.76rem; color:#64748b;}
        [data-testid="stChatMessage"] [data-testid="stExpander"] {border-radius:12px; border-color:#e2e8f0;}
        @media(max-width:700px) { [data-testid="stChatMessage"] {padding:.85rem;} .pipeline-card {padding:.75rem;} .pipeline-node {font-size:.69rem;} }

        /* Role-specific containers: independent of avatar type. */
        [class*="st-key-chat_user_"] [data-testid="stChatMessage"] {
            display: flex !important;
            flex-direction: row-reverse !important;
            align-self: flex-end !important;
            width: fit-content !important;
            max-width: 75% !important;
            margin: 0 0 1.1rem auto !important;
            background: #eef2f7 !important;
            border: 1px solid #dce3ed !important;
            border-radius: 22px 22px 5px 22px !important;
            padding: 1rem 1.15rem !important;
            box-sizing: border-box;
        }
        [class*="st-key-chat_user_"] [data-testid="stChatMessageContent"] {
            flex: 0 1 auto !important;
            width: auto !important;
            min-width: 0 !important;
            overflow-wrap: anywhere;
        }
        [class*="st-key-chat_user_"] [data-testid="stText"] {
            white-space: pre-wrap !important;
            overflow-wrap: anywhere;
        }
        [class*="st-key-chat_assistant_"] [data-testid="stChatMessage"] {
            display: flex !important;
            flex-direction: row !important;
            align-self: flex-start !important;
            width: 92% !important;
            max-width: 92% !important;
            margin: 0 auto 1.1rem 0 !important;
            border-radius: 22px 22px 22px 5px !important;
            box-sizing: border-box;
        }
        [class*="st-key-chat_assistant_"] [data-testid="stChatMessageContent"] {
            flex: 1 1 0 !important;
            min-width: 0 !important;
            overflow-wrap: anywhere;
        }
        @media (max-width: 768px) {
            [class*="st-key-chat_user_"] [data-testid="stChatMessage"] {
                max-width: 88% !important;
            }
            [class*="st-key-chat_assistant_"] [data-testid="stChatMessage"] {
                width: 100% !important;
                max-width: 100% !important;
            }
        }
        </style>
            """
        )


# ============================================================
# FRONTEND HELPERS
# ============================================================

SOURCE_DETAILS = {
    "db1": ("Lab Knowledge Base", "🏛️", "source-small-db"),
    "db2": ("Scientific Knowledge Base", "📚", "source-large-db"),
    "wiki": ("Wikipedia", "🌐", "source-wiki"),
    "free": ("DDGS Free Search", "🌍", "source-wiki"),
    "scholarly": ("CrossRef / Semantic Scholar", "🔬", "source-large-db"),
    "google": ("Google / SerpAPI", "🔎", "source-google"),
    "general": ("General knowledge (not externally verified)", "🧠", "source-wiki"),
    "greeting": ("Greeting Handler", "👋", "source-greeting"),
    "error": ("System unavailable", "⚠️", "source-error"),
}
SAFE_FALLBACK = "I could not produce an answer that passed the quality check. Please rephrase your question or provide additional context."


def approved(message):
    score = message.get("score")
    return (message.get("status") == "accepted" and message.get("valid") is True
            and isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and THRESHOLD < score <= 10
            and isinstance(message.get("content"), str)
            and bool(message["content"].strip())
            and not re.search(r"\bNOINFO\b", message["content"], re.I))


def sanitize_response(result, query, elapsed):
    # Only retain approved answer text or fixed, non-generated notices.
    message = dict(result)
    message.update(role="assistant", elapsed=elapsed)
    if approved(message):
        return message
    if query.lower().strip(" !?.") in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "greetings", "howdy"}:
        return {"role": "assistant", "content": "Hello! How can I help you explore bee research today?", "source": "greeting", "elapsed": elapsed}
    if message.get("status") in {"accepted", "rejected"}:
        message.update(content=SAFE_FALLBACK, status="rejected", evidence=[])
        return message
    return {"role": "assistant", "content": "The research assistant is temporarily unavailable. Please try again later.", "source": "error", "elapsed": elapsed}


def cited_references(message):
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", message.get("content", ""))
    ids = {int(n.strip()) for group in groups for n in group.split(",")}
    return [(i, item) for i, item in enumerate(message.get("evidence", []), 1) if i in ids]

def get_cited_source_label(message):
    source_labels = {
        "db1": "🏛️ Lab KB",
        "db2": "📚 Scientific KB",
        "wiki": "🌐 Wikipedia",
        "free": "🌍 Free Web Search",
        "scholarly": "🔬 Scholarly Search",
        "crossref": "🔬 CrossRef",
        "semantic_scholar": "🔬 Semantic Scholar",
        "google": "🔎 Google Search"
    }

    sources = []

    for _, item in cited_references(message):
        source = item.get("source", "")
        label = source_labels.get(source, "📄 Unknown Source")

        if label not in sources:
            sources.append(label)

    if sources:
        return " + ".join(sources)

    if message.get("source") == "general":
        return "🧠 General knowledge (not externally verified)"

    return "📄 No cited sources"

def render_answer_metadata(message):
    source = message.get("source")
    label, icon, css = SOURCE_DETAILS.get(source, ("Research assistant", "🐝", ""))
    chips = []
    if approved(message):
        cited_label = get_cited_source_label(message)
        chips.append(f'<span class="meta-item">{html.escape(cited_label)}</span>')
        chips.append('<span class="meta-item">🧠 Gemini</span>')
        chips.append(f'<span class="meta-item source-greeting">✓ Quality: {message["score"]:.1f}/10</span>')
    elif message.get("status") == "rejected":
        chips.append('<span class="meta-item source-error">Quality check not passed</span>')
    else:
        chips.append(f'<span class="meta-item {css}">{icon} {html.escape(label)}</span>')
    if message.get("history"):
        chips.append(f'<span class="meta-item">↻ Retries: {int(message.get("retries", 0))}/{MAX_RETRIES}</span>')
    if isinstance(message.get("elapsed"), (int, float)):
        chips.append(f'<span class="meta-item">⏱️ {message["elapsed"]:.2f} sec</span>')
    st.html('<div class="answer-meta">' + ''.join(chips) + '</div>')


PATH_STAGES = [
    ("db1", "🏛️ Lab KB"), ("db2", "📚 Scientific KB"),
    ("wiki", "🌐 Wikipedia"), ("free", "🌍 Free Search"),
    ("scholarly", "🔬 Scholarly"), ("google", "🔎 Google"),
    ("general", "🧠 General knowledge"),
]


def render_pipeline(message):
    visited = message.get("visited", [])
    if not visited:
        return
    nodes = []
    for source, label in PATH_STAGES:
        css = "success" if approved(message) and source == message.get("source") and source in visited else "active" if source in visited else ""
        nodes.append(f'<span class="pipeline-node {css}">{html.escape(label)}</span>')
    if message.get("history"):
        nodes.append('<span class="pipeline-node active">🧠 Gemini</span>')
        nodes.append('<span class="pipeline-node ' + ('success' if approved(message) else 'failed') + '">⚖️ Quality check</span>')
    track = '<span class="pipeline-arrow">→</span>'.join(nodes)
    st.html(f'<div class="pipeline-card"><div class="pipeline-heading">Retrieval path</div><div class="pipeline-track">{track}</div><div class="path-legend"><span>● Final source / passed</span><span>● Attempted</span><span>○ Not visited</span></div></div>')
    labels = dict(PATH_STAGES)
    st.caption("Recorded retrieval order: " + " → ".join(labels.get(x, str(x)) for x in visited) + ". The path above is a stage overview; earlier sources may also contribute evidence.")


def render_evaluation(message):
    history = message.get("history", [])
    if not history:
        return
    score = message.get("score")
    score_text = f"{score:.1f}/10" if message.get("valid") and isinstance(score, (float, int)) else "N/A"
    with st.expander(f"⚖️ AI response evaluation · {score_text}"):
        cols = st.columns(3)
        cols[0].metric("Final score", score_text)
        cols[1].metric("Retries", f'{message.get("retries", 0)}/{MAX_RETRIES}')
        cols[2].metric("Outcome", "Accepted" if approved(message) else "Rejected")
        rows = []
        for row in history:
            value = row.get("score")
            completeness = row.get("completeness")
            rows.append({"Attempt": row.get("attempt"), "Score": f"{value:.1f}" if isinstance(value, (int, float)) else "N/A", "Completeness": f"{completeness:.1f}" if isinstance(completeness, (int, float)) else "N/A", "Critical error": row.get("critical_error"), "Result": row.get("reason", "Not recorded")})
        st.dataframe(rows, hide_index=True, width='stretch')
        st.caption(f"Acceptance requires a score strictly above {THRESHOLD} and all backend quality gates. Scores are AI estimates, not scientific verification.")


def extract_reference_qa(text):
    text = str(text or "").strip()
    match = re.search(r"(?:^|\n|\s)Question:\s*(.*?)\s*Answer:\s*(.*)", text, re.I | re.S)
    return (match.group(1).strip(), match.group(2).strip()) if match else (None, text)


def render_evidence(message):
    if not approved(message) or not message.get("evidence"):
        return
    references = cited_references(message)
    labels = {"db1": "Lab KB", "db2": "Scientific KB", "wiki": "Wikipedia",
              "free": "Free Web Search", "scholarly": "Scholarly Search",
              "crossref": "CrossRef", "semantic_scholar": "Semantic Scholar",
              "google": "Google / SerpAPI"}
    with st.expander(f"📚 Cited references · {len(references)}"):
        for index, item in references:
            source = item.get("source", "")
            label = html.escape(labels.get(source, "Source not recorded"))
            title = html.escape(str(item.get("title") or "Retrieved reference"))
            url = item.get("url", "")
            link = ""
            try:
                parsed = urlsplit(url)
                if parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username and not parsed.password:
                    link = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">Open source ↗</a>'
            except (ValueError, TypeError):
                pass
            if source in {"db1", "db2"}:
                question, answer = extract_reference_qa(item.get("text"))
                body = ''
                if question:
                    body += f'<div class="ref-qa"><strong>Question:</strong> {html.escape(question)}</div>'
                heading = "Answer" if question else "Retrieved excerpt"
                body += f'<div class="ref-qa"><strong>{heading}:</strong> {html.escape(answer or "Excerpt unavailable.")}</div>'
            else:
                body = f'<div class="ref-title">{title}</div>'
            st.html(f'<div class="reference-card"><span class="ref-index">[{index}]</span><div class="ref-body">{body}<div class="ref-source">Source: <strong>{label}</strong></div>{link}</div></div>')
        if not references:
            st.caption("No numbered citations found in the approved answer.")
        st.caption(f"{len(message['evidence'])} evidence chunks retrieved · {len(references)} cited. Original citation numbers preserved.")


def render_message(message, index):
    role = "user" if message.get("role") == "user" else "assistant"
    with st.container(key=f"chat_{role}_{index}"):
        with st.chat_message(role, avatar="🧑‍🔬" if role == "user" else "🐝"):
            if role == "user":
                st.text(message.get("content", ""))
                return
            if approved(message) or message.get("source") in {"greeting", "error"}:
                st.markdown(message.get("content", ""), unsafe_allow_html=False)
            else:
                st.info(SAFE_FALLBACK)
            render_answer_metadata(message)
            render_pipeline(message)
            render_evaluation(message)
            render_evidence(message)


def clear_conversation():
    st.session_state.messages = []


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.html(
        """
        <div class="sidebar-profile">
            <div class="sidebar-profile-title">
                🐝 BeeMachine AI
            </div>
            <div class="sidebar-profile-text">
                A hybrid RAG assistant for laboratory information,
                bee research, pollinator science, entomology, and
                agricultural knowledge.
            </div>
        </div>
        """
    )

    st.html(
        '<div class="sidebar-section-title">Knowledge network</div>'
    )

    sidebar_sources = [
        (
            "🏛️",
            "Lab Knowledge Base",
            "People, projects, laboratory information, and BeeMachine.",
        ),
        (
            "📚",
            "Scientific Knowledge Base",
            "Entomology and agriculture books and websites.",
        ),
        (
            "🌐",
            "Wikipedia",
            "General reference fallback.",
        ),
        ("🌍", "DDGS", "Free web search fallback."),
        ("🔬", "CrossRef / Semantic Scholar", "Scholarly evidence retrieval."),
        (
            "🔎",
            "Google Search",
            "External web fallback through SerpAPI.",
        ),
        (
            "🧠",
            "Gemini",
            "Generates and independently evaluates candidate answers.",
        ),
    ]

    for icon, title, description in sidebar_sources:
        st.html(
            f"""
            <div class="sidebar-source">
                <div class="sidebar-source-icon">
                    {html.escape(icon)}
                </div>
                <div>
                    <div class="sidebar-source-title">
                        {html.escape(title)}
                    </div>
                    <div class="sidebar-source-text">
                        {html.escape(description)}
                    </div>
                </div>
            </div>
            """
        )

    st.divider()
    st.caption(f"Acceptance: > {THRESHOLD}/10 · Maximum retries: {MAX_RETRIES}")
    st.caption(f"Daily SerpAPI call limit: {DAILY_LIMIT if SERP_KEY else 0}")

    st.html(
        '<div class="sidebar-section-title">Conversation</div>'
    )

    st.caption(
        f"{len(st.session_state.messages)} message(s) in this session"
    )

    if st.button(
        "✨ New chat",
        width='stretch',
    ):
        clear_conversation()
        st.rerun()

    if st.button(
        "🗑️ Clear conversation",
        width='stretch',
    ):
        clear_conversation()
        st.rerun()

    st.divider()

    st.caption(
        "Answers may use retrieved evidence or labeled general knowledge. "
        "Verify important scientific conclusions using primary sources."
    )


# ============================================================
# TOP NAVIGATION
# ============================================================

st.html(
    """
    <div class="top-nav">
        <div class="brand-wrap">
            <div class="brand-icon">🐝</div>
            <div>
                <div class="brand-title">BeeMachine AI</div>
                <div class="brand-subtitle">
                    Scientific research assistant
                </div>
            </div>
        </div>

        <div class="status-pill">
            <span class="status-dot"></span>
            Adaptive retrieval enabled
        </div>
    </div>
    """
)


# ============================================================
# HERO
# ============================================================

if not st.session_state.messages:
    st.html(
        """
        <div class="hero">
            <div class="hero-content">
                <div class="hero-kicker">
                    🐝 AI Research Assistant
                </div>

                <h1 class="hero-title">
                    Explore bee research with
                    <span>intelligent retrieval</span>
                </h1>

                <p class="hero-subtitle">
                    Ask questions about BeeMachine, the laboratory,
                    researchers, ongoing projects, bees, pollinators,
                    entomology, and agricultural science. The assistant
                    searches trusted domain knowledge first and uses
                    external sources only when necessary.
                </p>

                <div class="hero-capabilities">
                    <span class="capability-chip">⚡ LangGraph</span>
                    <span class="capability-chip">🧩 Adaptive RAG</span>
                    <span class="capability-chip">🗄️ ChromaDB</span>
                    <span class="capability-chip">🧠 Gemini</span>
                    <span class="capability-chip">⚖️ LLM-as-a-Judge</span>
                </div>
            </div>
        </div>
        """
    )


    # ============================================================
    # SYSTEM METRICS
    # ============================================================

    st.html(
        """
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-label">Primary source</div>
                <div class="metric-value">Lab Knowledge Base</div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Scientific corpus</div>
                <div class="metric-value">Scientific knowledge base</div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Orchestration</div>
                <div class="metric-value">LangGraph Workflow</div>
            </div>

            <div class="metric-card">
                <div class="metric-label">Quality threshold</div>
                <div class="metric-value">Above 8.0 / 10</div>
            </div>
        </div>
        """
    )


# ============================================================
# QUICK ACTIONS
# ============================================================

selected_suggestion = None

if not st.session_state.messages:
    st.html(
        """
        <div class="empty-panel">
            <div class="empty-icon">🍯</div>
            <div class="empty-title">
                Begin exploring the BeeMachine knowledge network
            </div>
            <div class="empty-text">
                Choose a suggested topic below or enter your own
                research question in the chat input.
            </div>
        </div>
        """
    )

    st.html(
        """
        <div class="section-row">
            <div class="section-title">Quick actions</div>
            <div class="section-caption">
                Select a topic to begin
            </div>
        </div>
        """
    )

    quick_actions = [
        ("🐝 What is BeeMachine?", "What is BeeMachine and how does it work?"),
        (
            "👩‍🔬 Meet the lab",
            "Who are the researchers and students in the Brian Spiesman's lab, and what are their research areas?",
        ),
        (
            "🔬 Research projects",
            "What research projects are currently being conducted in the Brian Spiesman's lab?",
        ),
        (
            "🌼 Bee science",
            "Explain the ecological importance of bees and pollinators.",
        ),
        (
            "📚 Scientific resources",
            "What scientific topics are covered by the entomology knowledge base?",
        ),
        (
            "🌎 Bee conservation",
            "What are the major threats to bees and how can they be protected?",
        ),
    ]

    for row_start in range(0, len(quick_actions), 3):
        columns = st.columns(3)

        for column, (button_label, query) in zip(
            columns,
            quick_actions[row_start:row_start + 3],
        ):
            with column:
                if st.button(
                    button_label,
                    width='stretch',
                    key=f"quick_{row_start}_{button_label}",
                ):
                    selected_suggestion = query


# ============================================================
# CONVERSATION HEADER
# ============================================================

st.html(
    """
    <div class="section-row">
        <div class="section-title">Conversation</div>
        <div class="section-caption">
            Quality-checked responses
        </div>
    </div>
    """
)


# ============================================================
# CHAT HISTORY AND QUERY PROCESSING
# ============================================================

for index, message in enumerate(st.session_state.messages):
    render_message(message, index)

query = st.chat_input(
    "Ask about BeeMachine, the lab, researchers, bees, or entomology...",
    max_chars=2000,
) or selected_suggestion

if query and query.strip():
    query = query.strip()
    user_message = {"role": "user", "content": query}
    st.session_state.messages.append(user_message)
    render_message(user_message, len(st.session_state.messages) - 1)
    start = time.perf_counter()
    with st.status("Retrieving evidence and evaluating the answer…", expanded=False) as status:
        try:
            result = generate_response(query)
            message = sanitize_response(result, query, time.perf_counter() - start)
        except Exception:
            logger.warning("Frontend response processing failed")
            message = sanitize_response({}, query, time.perf_counter() - start)
        status.update(label="Response ready" if approved(message) or message.get("source") == "greeting" else "No approved answer available", state="complete" if approved(message) or message.get("source") == "greeting" else "error", expanded=False)
    st.session_state.messages.append(message)
    st.rerun()
