import html
import os
import time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai

from crawler import (
    DEFAULT_DELAY_SECONDS,
    DEFAULT_LOG_FILE,
    DEFAULT_URL,
    PAPER_COLUMNS,
    PaperParsingError,
    _count_authors,
    _format_duration,
    _normalize_arxiv_id,
    compute_paper_statistics,
    crawl_paper_detail,
    extract_paper_info,
    get_arxiv_ids,
    get_crawler_logger,
    get_veterinary_arxiv_ids,
    load_existing_papers,
)
from process_all_papers import (
    DEFAULT_DELAY_SECONDS as DEFAULT_SUMMARY_DELAY,
    SUMMARY_COLUMNS,
    _is_filled,
    _summarize_with_retry,
)
from summarize_paper import (
    DEFAULT_MODEL,
    ENV_PATH,
    load_gemini_api_key,
    summarize_paper,
)

BASE_DIR = Path(__file__).resolve().parent
PAPERS_CSV = BASE_DIR / "papers.csv"
SUMMARY_CSV = BASE_DIR / "papers_with_summary.csv"
LOG_FILE = BASE_DIR / DEFAULT_LOG_FILE

st.set_page_config(
    page_title="Paper Brief — 논문 요약 대시보드",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Apple Liquid Glass Design System CSS (iOS 26 / macOS Tahoe inspired)
# ---------------------------------------------------------------------------
APPLE_CSS = """
<style>
:root {
    --lg-text: #1D1D1F;
    --lg-subtext: #515156;
    --lg-tertiary: #6E6E73;
    --lg-blue: #0071E3;
    --lg-blue-bright: #0A84FF;
    --lg-green: #248A3D;
    --lg-glass-bg: linear-gradient(
        155deg,
        rgba(255, 255, 255, 0.72) 0%,
        rgba(255, 255, 255, 0.48) 100%
    );
    --lg-glass-bg-strong: linear-gradient(
        160deg,
        rgba(255, 255, 255, 0.84) 0%,
        rgba(255, 255, 255, 0.58) 100%
    );
    --lg-border: rgba(255, 255, 255, 0.78);
    --lg-outer-hairline: rgba(15, 23, 42, 0.06);
    --lg-shadow:
        inset 0 1.5px 1px rgba(255, 255, 255, 0.94),
        inset 1px 0 1px rgba(255, 255, 255, 0.55),
        inset 0 -1px 2px rgba(15, 23, 42, 0.05),
        0 10px 30px rgba(15, 23, 42, 0.07),
        0 2px 6px rgba(15, 23, 42, 0.03);
    --lg-shadow-hover:
        inset 0 1.5px 1.5px rgba(255, 255, 255, 0.98),
        inset 1px 0 1px rgba(255, 255, 255, 0.70),
        inset 0 -1px 2px rgba(15, 23, 42, 0.05),
        0 18px 42px rgba(0, 113, 227, 0.11),
        0 4px 12px rgba(15, 23, 42, 0.05);
}

html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text",
        "Apple SD Gothic Neo", "Pretendard", "Helvetica Neue", sans-serif !important;
    color: var(--lg-text);
    -webkit-font-smoothing: antialiased;
}

/* Luminous Apple Ambient Mesh Wallpaper for Glass Refraction */
.stApp {
    background:
        radial-gradient(62% 52% at 12% 8%, rgba(10, 132, 255, 0.18) 0%, rgba(10, 132, 255, 0) 68%),
        radial-gradient(50% 48% at 88% 12%, rgba(90, 200, 250, 0.22) 0%, rgba(90, 200, 250, 0) 66%),
        radial-gradient(52% 46% at 80% 82%, rgba(175, 130, 255, 0.16) 0%, rgba(175, 130, 255, 0) 68%),
        radial-gradient(48% 45% at 16% 86%, rgba(52, 199, 89, 0.13) 0%, rgba(52, 199, 89, 0) 68%),
        linear-gradient(180deg, #EAF0F9 0%, #F2F5FA 48%, #EEF2F8 100%) !important;
    background-attachment: fixed !important;
}

/* Translucent Liquid Glass Header Bar */
header[data-testid="stHeader"] {
    background: rgba(242, 246, 252, 0.42) !important;
    backdrop-filter: blur(22px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(180%) !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.55);
}

/* Hide default Streamlit colored top line & footer */
div[data-testid="stDecoration"] {
    display: none;
}
footer {
    visibility: hidden;
}

/* Main container breathing room */
.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 4rem !important;
    max-width: 1180px !important;
}

/* Liquid Glass Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        rgba(255, 255, 255, 0.62) 0%,
        rgba(248, 251, 255, 0.46) 100%
    ) !important;
    backdrop-filter: blur(32px) saturate(200%) !important;
    -webkit-backdrop-filter: blur(32px) saturate(200%) !important;
    border-right: 1px solid rgba(255, 255, 255, 0.72) !important;
    box-shadow: 4px 0 24px rgba(15, 23, 42, 0.04);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.6rem !important;
}

/* Hero header */
.apple-hero {
    margin-bottom: 1.6rem;
}
.apple-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 980px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--lg-blue);
    background: rgba(255, 255, 255, 0.62);
    backdrop-filter: blur(16px) saturate(180%);
    -webkit-backdrop-filter: blur(16px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.85);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 4px 14px rgba(0, 113, 227, 0.08);
    margin-bottom: 0.65rem;
}
.apple-title {
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.032em;
    line-height: 1.15;
    color: var(--lg-text);
    margin: 0 0 0.45rem 0;
}
.apple-subtitle {
    font-size: 1.02rem;
    font-weight: 400;
    color: var(--lg-subtext);
    line-height: 1.55;
    margin: 0;
}

/* Shared Specular Sheen Layer */
.kpi-card,
.paper-card,
.apple-panel,
.sidebar-card {
    position: relative;
    overflow: hidden;
    background: var(--lg-glass-bg);
    backdrop-filter: blur(26px) saturate(195%);
    -webkit-backdrop-filter: blur(26px) saturate(195%);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-shadow);
}
.kpi-card::before,
.paper-card::before,
.apple-panel::before,
.sidebar-card::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: linear-gradient(
        135deg,
        rgba(255, 255, 255, 0.62) 0%,
        rgba(255, 255, 255, 0.14) 28%,
        rgba(255, 255, 255, 0.0) 58%
    );
    pointer-events: none;
    z-index: 0;
}
.kpi-card > *,
.paper-card > *,
.apple-panel > *,
.sidebar-card > * {
    position: relative;
    z-index: 1;
}

/* KPI Metric Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin: 1rem 0 1.6rem 0;
}
@media (max-width: 900px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
.kpi-card {
    border-radius: 22px;
    padding: 19px 21px;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
}
.kpi-card:hover {
    transform: translateY(-2px) scale(1.008);
    box-shadow: var(--lg-shadow-hover);
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--lg-subtext);
    margin-bottom: 6px;
}
.kpi-value {
    font-size: 1.68rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--lg-text);
    line-height: 1.2;
}
.kpi-caption {
    font-size: 0.76rem;
    color: var(--lg-tertiary);
    margin-top: 6px;
}

/* Liquid Glass Floating Pill Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: linear-gradient(
        180deg,
        rgba(255, 255, 255, 0.52) 0%,
        rgba(255, 255, 255, 0.34) 100%
    );
    backdrop-filter: blur(26px) saturate(190%);
    -webkit-backdrop-filter: blur(26px) saturate(190%);
    padding: 5px;
    border-radius: 980px;
    width: fit-content;
    border: 1px solid rgba(255, 255, 255, 0.76) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.9),
        0 8px 24px rgba(15, 23, 42, 0.06);
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 980px !important;
    padding: 8px 20px !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    color: var(--lg-subtext) !important;
    background: transparent !important;
    border: none !important;
    height: auto !important;
    transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
.stTabs [data-baseweb="tab"]:hover {
    color: var(--lg-text) !important;
    background: rgba(255, 255, 255, 0.32) !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(
        180deg,
        rgba(255, 255, 255, 0.96) 0%,
        rgba(255, 255, 255, 0.78) 100%
    ) !important;
    color: var(--lg-text) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 1),
        0 4px 14px rgba(15, 23, 42, 0.09) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {
    display: none !important;
}

/* Liquid Glass Pill Buttons */
.stButton > button, .stDownloadButton > button {
    border-radius: 980px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 0.48rem 1.25rem !important;
    border: 1px solid rgba(255, 255, 255, 0.82) !important;
    background: linear-gradient(
        180deg,
        rgba(255, 255, 255, 0.78) 0%,
        rgba(255, 255, 255, 0.54) 100%
    ) !important;
    backdrop-filter: blur(18px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
    color: var(--lg-text) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.95),
        0 4px 14px rgba(15, 23, 42, 0.06) !important;
    transition: all 0.22s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    transform: translateY(-1px);
    background: linear-gradient(
        180deg,
        rgba(255, 255, 255, 0.92) 0%,
        rgba(255, 255, 255, 0.70) 100%
    ) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 1),
        0 8px 20px rgba(15, 23, 42, 0.09) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(
        180deg,
        rgba(28, 138, 255, 0.90) 0%,
        rgba(0, 113, 227, 0.96) 100%
    ) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.36) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.52),
        0 6px 20px rgba(0, 113, 227, 0.30) !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    background: linear-gradient(
        180deg,
        rgba(42, 148, 255, 0.94) 0%,
        rgba(0, 119, 237, 0.98) 100%
    ) !important;
    box-shadow:
        inset 0 1px 1.5px rgba(255, 255, 255, 0.62),
        0 10px 26px rgba(0, 113, 227, 0.38) !important;
}

/* Liquid Glass Inputs & Selects */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
textarea {
    border-radius: 14px !important;
    background: rgba(255, 255, 255, 0.62) !important;
    backdrop-filter: blur(18px) saturate(180%) !important;
    -webkit-backdrop-filter: blur(18px) saturate(180%) !important;
    border: 1px solid rgba(255, 255, 255, 0.80) !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.85),
        0 2px 10px rgba(15, 23, 42, 0.04) !important;
}

/* Liquid Glass Editorial Paper Card */
.paper-card {
    border-radius: 24px;
    padding: 23px 26px 19px 26px;
    margin-bottom: 10px;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease;
}
.paper-card:hover {
    transform: translateY(-2px);
    box-shadow: var(--lg-shadow-hover);
}
.paper-meta-row {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
}
.pill {
    display: inline-flex;
    align-items: center;
    padding: 4px 11px;
    border-radius: 980px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.75);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.75);
}
.pill-ai {
    background: rgba(0, 113, 227, 0.13);
    color: #005BB8;
}
.pill-vet {
    background: rgba(52, 199, 89, 0.15);
    color: #167A32;
}
.pill-other {
    background: rgba(142, 142, 147, 0.14);
    color: #3A3A3C;
}
.pill-done {
    background: rgba(255, 255, 255, 0.68);
    color: #1D1D1F;
}
.pill-pending {
    background: rgba(255, 149, 0, 0.16);
    color: #A84B00;
}
.meta-text {
    font-size: 0.78rem;
    color: var(--lg-tertiary);
    font-weight: 500;
}
.paper-headline {
    font-size: 1.24rem;
    font-weight: 700;
    letter-spacing: -0.022em;
    color: var(--lg-text);
    line-height: 1.35;
    margin: 0 0 6px 0;
}
.paper-orig-title {
    font-size: 0.92rem;
    font-weight: 500;
    color: var(--lg-subtext);
    line-height: 1.45;
    margin: 0 0 12px 0;
}
.paper-preview {
    font-size: 0.92rem;
    color: #2C2C2E;
    line-height: 1.66;
    margin: 0;
}

/* Liquid Glass Summary Callout Boxes */
.summary-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 12px;
    margin-top: 8px;
    margin-bottom: 14px;
}
.summary-box {
    border-radius: 16px;
    padding: 16px 19px;
    backdrop-filter: blur(18px) saturate(180%);
    -webkit-backdrop-filter: blur(18px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.78);
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.88),
        0 4px 16px rgba(15, 23, 42, 0.04);
}
.summary-box-easy {
    background: rgba(226, 240, 255, 0.56);
}
.summary-box-world {
    background: rgba(226, 248, 233, 0.56);
}
.summary-box-limit {
    background: rgba(255, 245, 224, 0.62);
}
.summary-box-abstract {
    background: rgba(255, 255, 255, 0.52);
}
.summary-box-title {
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-bottom: 6px;
}
.title-easy { color: #005BB8; }
.title-world { color: #167A32; }
.title-limit { color: #A84B00; }
.title-abstract { color: #515156; }
.summary-box-body {
    font-size: 0.93rem;
    line-height: 1.68;
    color: #1D1D1F;
    white-space: pre-line;
}

/* Liquid Glass Surface Panel */
.apple-panel {
    border-radius: 24px;
    padding: 22px 26px;
    margin-bottom: 16px;
}
.section-heading {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--lg-text);
    margin: 0 0 4px 0;
}
.section-desc {
    font-size: 0.88rem;
    color: var(--lg-subtext);
    margin: 0;
}

/* Liquid Glass Expander */
div[data-testid="stExpander"] {
    background: linear-gradient(
        160deg,
        rgba(255, 255, 255, 0.64) 0%,
        rgba(255, 255, 255, 0.42) 100%
    ) !important;
    backdrop-filter: blur(22px) saturate(185%) !important;
    -webkit-backdrop-filter: blur(22px) saturate(185%) !important;
    border: 1px solid rgba(255, 255, 255, 0.76) !important;
    border-radius: 18px !important;
    box-shadow:
        inset 0 1px 1px rgba(255, 255, 255, 0.88),
        0 6px 20px rgba(15, 23, 42, 0.04) !important;
    margin-bottom: 18px;
}
div[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    color: var(--lg-blue) !important;
}

/* Liquid Glass Charts & DataFrames */
div[data-testid="stVegaLiteChart"],
div[data-testid="stDataFrame"] {
    background: var(--lg-glass-bg) !important;
    backdrop-filter: blur(24px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(190%) !important;
    border: 1px solid var(--lg-border) !important;
    border-radius: 20px !important;
    padding: 14px 16px !important;
    box-shadow: var(--lg-shadow) !important;
}

/* Link pills */
.link-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 10px;
}
.apple-link-btn {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 7px 15px;
    border-radius: 980px;
    font-size: 0.82rem;
    font-weight: 600;
    text-decoration: none !important;
    background: rgba(255, 255, 255, 0.68);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.85);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), 0 3px 10px rgba(15, 23, 42, 0.05);
    color: #1D1D1F !important;
    transition: all 0.18s ease;
}
.apple-link-btn:hover {
    transform: translateY(-1px);
    background: rgba(255, 255, 255, 0.90);
}
.apple-link-btn-primary {
    background: rgba(0, 113, 227, 0.14);
    border-color: rgba(0, 113, 227, 0.22);
    color: #005BB8 !important;
}
.apple-link-btn-primary:hover {
    background: rgba(0, 113, 227, 0.22);
}

/* Sidebar Liquid Glass Card */
.sidebar-card {
    border-radius: 18px;
    padding: 15px 17px;
    margin-bottom: 12px;
}
.sidebar-brand {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--lg-text);
    margin-bottom: 2px;
}
.sidebar-sub {
    font-size: 0.8rem;
    color: var(--lg-subtext);
    margin-bottom: 14px;
}
.status-dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.dot-green {
    background: #34C759;
    box-shadow: 0 0 8px rgba(52, 199, 89, 0.55);
}
.dot-orange {
    background: #FF9500;
    box-shadow: 0 0 8px rgba(255, 149, 0, 0.55);
}
</style>
"""
st.markdown(APPLE_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Helpers
# ---------------------------------------------------------------------------
ALL_COLUMNS = [*PAPER_COLUMNS, *SUMMARY_COLUMNS]


def get_gemini_key_source() -> str | None:
    """유효한 GEMINI_API_KEY가 설정된 출처를 반환합니다(키 값은 노출하지 않음)."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key and key not in {"your_api_key_here", "YOUR_GEMINI_API_KEY"}:
        return ".env.local / 환경변수"
    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key not in {"your_api_key_here", "YOUR_GEMINI_API_KEY"}:
            return "Streamlit Secrets"
    except Exception:
        pass
    return None


def has_gemini_api_key() -> bool:
    """`.env.local`, 환경변수 또는 Streamlit Secrets에 유효한 GEMINI_API_KEY가 있는지 확인합니다."""
    return get_gemini_key_source() is not None


def load_combined_papers() -> pd.DataFrame:
    """`papers.csv`와 `papers_with_summary.csv`를 병합해 최신 통합 DataFrame을 반환합니다."""
    base_df = load_existing_papers(PAPERS_CSV)
    summary_df = pd.DataFrame(columns=ALL_COLUMNS)

    if SUMMARY_CSV.exists() and SUMMARY_CSV.stat().st_size > 0:
        try:
            raw_sum = pd.read_csv(SUMMARY_CSV, dtype={"arxiv_id": str})
            raw_sum = raw_sum.rename(
                columns={"published_date": "submitted_date", "subjects": "categories"}
            )
            for col in ALL_COLUMNS:
                if col not in raw_sum.columns:
                    raw_sum[col] = ""
            raw_sum["arxiv_id"] = raw_sum["arxiv_id"].astype(str).map(_normalize_arxiv_id)
            summary_df = raw_sum[ALL_COLUMNS].fillna("").astype(str)
        except pd.errors.EmptyDataError:
            pass

    if base_df.empty and summary_df.empty:
        return pd.DataFrame(columns=ALL_COLUMNS)

    if base_df.empty:
        df = summary_df.copy()
    else:
        df = base_df.copy()
        for col in SUMMARY_COLUMNS:
            df[col] = ""
        df = df[ALL_COLUMNS].fillna("").astype(str)

        if not summary_df.empty:
            summary_map = {
                row["arxiv_id"]: {col: row[col] for col in SUMMARY_COLUMNS}
                for _, row in summary_df.iterrows()
                if row["arxiv_id"]
            }
            for idx, row in df.iterrows():
                aid = row["arxiv_id"]
                if aid in summary_map:
                    for col in SUMMARY_COLUMNS:
                        if _is_filled(summary_map[aid][col]):
                            df.at[idx, col] = summary_map[aid][col]

            # summary_df에만 존재하는 행도 보존
            existing_ids = set(df["arxiv_id"])
            extra_rows = summary_df[~summary_df["arxiv_id"].isin(existing_ids)]
            if not extra_rows.empty:
                df = pd.concat([df, extra_rows], ignore_index=True)

    df = df.drop_duplicates(subset=["arxiv_id"], keep="first").reset_index(drop=True)
    for col in ALL_COLUMNS:
        df[col] = df[col].fillna("").astype(str)
    return df


def save_combined_papers(df: pd.DataFrame) -> None:
    """통합 DataFrame을 `papers.csv`와 `papers_with_summary.csv`에 일관되게 저장합니다."""
    clean_df = df.copy()
    for col in ALL_COLUMNS:
        if col not in clean_df.columns:
            clean_df[col] = ""
    clean_df = clean_df[ALL_COLUMNS].drop_duplicates(subset=["arxiv_id"], keep="first")
    clean_df["arxiv_id"] = clean_df["arxiv_id"].astype(str).map(_normalize_arxiv_id)

    clean_df[PAPER_COLUMNS].to_csv(PAPERS_CSV, index=False, encoding="utf-8-sig")
    clean_df[ALL_COLUMNS].to_csv(SUMMARY_CSV, index=False, encoding="utf-8-sig")


def is_row_summarized(row: pd.Series) -> bool:
    return all(_is_filled(row.get(col, "")) for col in SUMMARY_COLUMNS)


def topic_pill_html(topic: str) -> str:
    safe = html.escape(topic or "미분류")
    if "AI" in topic and "수의학" in topic:
        return (
            '<span class="pill pill-ai">AI</span>'
            '<span class="pill pill-vet">수의학</span>'
        )
    if "수의학" in topic:
        return f'<span class="pill pill-vet">{safe}</span>'
    if "AI" in topic:
        return f'<span class="pill pill-ai">{safe}</span>'
    return f'<span class="pill pill-other">{safe}</span>'


def render_summary_blocks_html(
    summary_easy: str,
    real_world: str,
    limitations: str,
    abstract: str = "",
) -> str:
    easy_html = html.escape(summary_easy)
    world_html = html.escape(real_world)
    limit_html = html.escape(limitations)
    parts = [
        '<div class="summary-grid">',
        f"""
        <div class="summary-box summary-box-easy">
            <div class="summary-box-title title-easy">쉬운 설명 · 중학생 눈높이</div>
            <div class="summary-box-body">{easy_html}</div>
        </div>
        """,
        f"""
        <div class="summary-box summary-box-world">
            <div class="summary-box-title title-world">현실 적용 · 어디에 쓰일까</div>
            <div class="summary-box-body">{world_html}</div>
        </div>
        """,
        f"""
        <div class="summary-box summary-box-limit">
            <div class="summary-box-title title-limit">한계점 · 앞으로의 과제</div>
            <div class="summary-box-body">{limit_html}</div>
        </div>
        """,
    ]
    if abstract:
        abs_html = html.escape(abstract)
        parts.append(
            f"""
            <div class="summary-box summary-box-abstract">
                <div class="summary-box-title title-abstract">원문 초록 (Abstract)</div>
                <div class="summary-box-body">{abs_html}</div>
            </div>
            """
        )
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Load Data & Sidebar
# ---------------------------------------------------------------------------
df_all = load_combined_papers()
api_ready = has_gemini_api_key()
stats_all = compute_paper_statistics(df_all, top_n_keywords=15)
summarized_mask = df_all.apply(is_row_summarized, axis=1) if not df_all.empty else pd.Series(dtype=bool)
summarized_count = int(summarized_mask.sum()) if not df_all.empty else 0
total_count = len(df_all)
summary_ratio = (summarized_count / total_count) if total_count > 0 else 0.0

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">Paper Brief</div>
        <div class="sidebar-sub">arXiv 크롤링 · Gemini 쉬운 논문 요약</div>
        """,
        unsafe_allow_html=True,
    )

    key_source = get_gemini_key_source()
    api_dot = "dot-green" if api_ready else "dot-orange"
    api_status = (
        f"연결됨 ({key_source})"
        if key_source
        else "미설정 (Secrets / .env.local 확인)"
    )
    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="kpi-label">Gemini API 상태</div>
            <div style="font-size:0.88rem;font-weight:600;color:#1D1D1F;margin-bottom:4px;">
                <span class="status-dot {api_dot}"></span>{api_status}
            </div>
            <div style="font-size:0.76rem;color:#86868B;">모델: {html.escape(DEFAULT_MODEL)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="kpi-label">라이브러리 현황</div>
            <div style="font-size:1.35rem;font-weight:700;letter-spacing:-0.02em;color:#1D1D1F;">
                {summarized_count} / {total_count}편 요약됨
            </div>
            <div style="font-size:0.76rem;color:#86868B;margin-top:2px;">
                완료율 {summary_ratio * 100:.0f}%
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(summary_ratio)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("데이터 새로고침", width="stretch"):
        st.rerun()

    if SUMMARY_CSV.exists():
        st.download_button(
            label="요약 포함 CSV 다운로드",
            data=SUMMARY_CSV.read_bytes(),
            file_name="papers_with_summary.csv",
            mime="text/csv",
            width="stretch",
        )
    if PAPERS_CSV.exists():
        st.download_button(
            label="원본 크롤링 CSV 다운로드",
            data=PAPERS_CSV.read_bytes(),
            file_name="papers.csv",
            mime="text/csv",
            width="stretch",
        )


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="apple-hero">
        <div class="apple-eyebrow">Research Intelligence · Liquid Glass</div>
        <h1 class="apple-title">논문 요약 대시보드</h1>
        <p class="apple-subtitle">
            최신 AI · 수의학 arXiv 논문을 안전하게 수집하고, 누구나 이해할 수 있는 쉬운 한국어 요약으로 한눈에 살펴보세요.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top-level Apple Segmented Tabs
tab_library, tab_crawl, tab_summary, tab_insights = st.tabs(
    ["라이브러리", "논문 크롤링", "AI 요약 스튜디오", "통계 · 로그"]
)


# ===========================================================================
# TAB 1: 라이브러리 (Paper Reader & Search)
# ===========================================================================
with tab_library:
    top_kw = stats_all["top_keywords"][0] if stats_all["top_keywords"] else ("-", 0)
    topic_counts = stats_all["topic_counts"]
    ai_cnt = topic_counts.get("AI", 0)
    vet_cnt = topic_counts.get("수의학", 0)

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">총 논문 수</div>
                <div class="kpi-value">{stats_all['total_papers']}편</div>
                <div class="kpi-caption">AI {ai_cnt}편 · 수의학 {vet_cnt}편</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">AI 쉬운 요약 완료</div>
                <div class="kpi-value">{summarized_count}편</div>
                <div class="kpi-caption">미요약 {max(0, total_count - summarized_count)}편</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">평균 저자 수</div>
                <div class="kpi-value">{stats_all['avg_authors']:.1f}명</div>
                <div class="kpi-caption">최소 {stats_all['min_authors']}명 ~ 최대 {stats_all['max_authors']}명</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">최다 등장 키워드</div>
                <div class="kpi-value">{html.escape(str(top_kw[0]))}</div>
                <div class="kpi-caption">제목 · 초록 내 {top_kw[1]}회 등장</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_all.empty:
        st.info("아직 저장된 논문이 없습니다. 상단 '논문 크롤링' 탭에서 최신 논문을 수집해 보세요.")
    else:
        f_col1, f_col2, f_col3, f_col4 = st.columns([2.6, 1.1, 1.1, 1.0])
        with f_col1:
            search_query = st.text_input(
                "검색",
                placeholder="제목, 한줄 요약, 초록, 저자, arXiv ID 검색...",
                label_visibility="collapsed",
            )
        with f_col2:
            topic_options = ["전체 분야"] + sorted(
                {t for t in df_all["topic"].unique() if t}
            )
            selected_topic = st.selectbox(
                "분야", topic_options, label_visibility="collapsed"
            )
        with f_col3:
            summary_filter = st.selectbox(
                "요약 상태",
                ["전체 상태", "요약 완료", "미요약"],
                label_visibility="collapsed",
            )
        with f_col4:
            sort_option = st.selectbox(
                "정렬",
                ["최신 ID순", "저장순", "제목순"],
                label_visibility="collapsed",
            )

        filtered_df = df_all.copy()
        if selected_topic != "전체 분야":
            filtered_df = filtered_df[
                filtered_df["topic"].str.contains(selected_topic, na=False)
            ]
        if summary_filter == "요약 완료":
            filtered_df = filtered_df[filtered_df.apply(is_row_summarized, axis=1)]
        elif summary_filter == "미요약":
            filtered_df = filtered_df[~filtered_df.apply(is_row_summarized, axis=1)]

        if search_query.strip():
            q = search_query.strip().lower()
            mask = (
                filtered_df["title"].str.lower().str.contains(q, regex=False, na=False)
                | filtered_df["summary_one_line"].str.lower().str.contains(q, regex=False, na=False)
                | filtered_df["summary_easy"].str.lower().str.contains(q, regex=False, na=False)
                | filtered_df["abstract"].str.lower().str.contains(q, regex=False, na=False)
                | filtered_df["authors"].str.lower().str.contains(q, regex=False, na=False)
                | filtered_df["arxiv_id"].str.lower().str.contains(q, regex=False, na=False)
            )
            filtered_df = filtered_df[mask]

        if sort_option == "최신 ID순":
            filtered_df = filtered_df.sort_values(by="arxiv_id", ascending=False)
        elif sort_option == "제목순":
            filtered_df = filtered_df.sort_values(by="title", ascending=True)

        head_left, head_right = st.columns([3, 1])
        with head_left:
            st.markdown(
                f"<div style='font-size:0.86rem;color:#6E6E73;margin:6px 0 12px 2px;'>"
                f"검색 결과 <strong style='color:#1D1D1F;'>{len(filtered_df)}편</strong></div>",
                unsafe_allow_html=True,
            )
        with head_right:
            page_limit = st.selectbox(
                "표시 수",
                options=[10, 20, 50],
                index=0,
                format_func=lambda n: f"{n}편씩 보기",
                label_visibility="collapsed",
            )

        if filtered_df.empty:
            st.info("조건에 맞는 논문이 없습니다. 검색어나 필터를 조정해 보세요.")
        else:
            display_df = filtered_df.head(page_limit)
            for row_idx, row in display_df.iterrows():
                aid = row["arxiv_id"]
                topic = row["topic"]
                title = row["title"]
                authors = row["authors"]
                submitted = row["submitted_date"]
                category = row["categories"]
                abstract = row["abstract"]
                abs_url = row["url"] or f"https://arxiv.org/abs/{aid}"
                pdf_url = row["pdf_url"] or f"https://arxiv.org/pdf/{aid}"

                has_sum = is_row_summarized(row)
                one_line = row["summary_one_line"] if has_sum else title
                preview_text = row["summary_easy"] if has_sum else abstract[:260] + ("..." if len(abstract) > 260 else "")
                status_badge = (
                    '<span class="pill pill-done">요약 완료</span>'
                    if has_sum
                    else '<span class="pill pill-pending">미요약</span>'
                )

                card_html = f"""
                <div class="paper-card">
                    <div class="paper-meta-row">
                        {topic_pill_html(topic)}
                        {status_badge}
                        <span class="meta-text">arXiv:{html.escape(aid)}</span>
                        <span class="meta-text">· {html.escape(submitted or '날짜 미상')}</span>
                        <span class="meta-text">· {html.escape(category)}</span>
                    </div>
                    <div class="paper-headline">{html.escape(one_line)}</div>
                    <div class="paper-orig-title">{html.escape(title)}</div>
                    <p class="paper-preview">{html.escape(preview_text)}</p>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)

                with st.expander("상세 요약 · 원문 초록 · PDF 열기"):
                    if has_sum:
                        st.markdown(
                            render_summary_blocks_html(
                                row["summary_easy"],
                                row["real_world"],
                                row["limitations"],
                                abstract=abstract,
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f"""
                            <div class="summary-box summary-box-abstract" style="margin-bottom:12px;">
                                <div class="summary-box-title title-abstract">원문 초록 (Abstract)</div>
                                <div class="summary-box-body">{html.escape(abstract)}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    st.markdown(
                        f"<div style='font-size:0.84rem;color:#6E6E73;margin-bottom:8px;'>"
                        f"<strong>저자 ({_count_authors(authors)}명):</strong> {html.escape(authors)}</div>",
                        unsafe_allow_html=True,
                    )

                    link_col, action_col = st.columns([2.2, 1.0])
                    with link_col:
                        st.markdown(
                            f"""
                            <div class="link-row">
                                <a class="apple-link-btn apple-link-btn-primary" href="{html.escape(abs_url)}" target="_blank">arXiv 페이지 ↗</a>
                                <a class="apple-link-btn" href="{html.escape(pdf_url)}" target="_blank">PDF 열기 ↗</a>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with action_col:
                        btn_label = "AI 다시 요약" if has_sum else "AI 쉬운 요약 생성"
                        if st.button(
                            btn_label,
                            key=f"resum_{aid}_{row_idx}",
                            type="primary" if not has_sum else "secondary",
                            width="stretch",
                        ):
                            if not api_ready:
                                st.error(".env.local에 GEMINI_API_KEY를 먼저 입력해 주세요.")
                            else:
                                with st.spinner(f"{DEFAULT_MODEL}로 요약 생성 중..."):
                                    try:
                                        res = summarize_paper(title=title, abstract=abstract)
                                        updated = load_combined_papers()
                                        match_idx = updated.index[updated["arxiv_id"] == aid]
                                        if len(match_idx) > 0:
                                            i = match_idx[0]
                                            updated.at[i, "summary_one_line"] = res["summary_one_line"]
                                            updated.at[i, "summary_easy"] = res["summary_easy"]
                                            updated.at[i, "real_world"] = res["real-world"]
                                            updated.at[i, "limitations"] = res["limitations"]
                                            save_combined_papers(updated)
                                        st.success(f"요약 완료: {res['summary_one_line']}")
                                        st.rerun()
                                    except Exception as exc:
                                        st.error(f"요약 실패: {exc}")


# ===========================================================================
# TAB 2: 논문 크롤링 (Batch Safe Crawler + Single Paper Inspector)
# ===========================================================================
with tab_crawl:
    crawl_mode = st.radio(
        "크롤링 모드",
        ["카테고리 일괄 크롤링 (AI · 수의학)", "단일 논문 URL / ID 조회"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if crawl_mode == "카테고리 일괄 크롤링 (AI · 수의학)":
        st.markdown(
            """
            <div class="apple-panel">
                <div class="section-heading">안전한 다중 논문 크롤링</div>
                <div class="section-desc">
                    기존 papers.csv에 저장된 arXiv ID는 자동으로 건너뛰고, 새로운 논문만 요청 전 대기·오류 처리·로그 기록을 적용해 수집합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            include_ai = st.checkbox("AI 카테고리 (cs.AI 최신 목록)", value=True)
            include_vet = st.checkbox("수의학 키워드 검색 (arXiv Search)", value=True)
            vet_query = st.text_input(
                "수의학 검색 키워드",
                value="veterinary",
                disabled=not include_vet,
            )
        with c2:
            max_per_topic = st.slider(
                "분야별 최대 조회 편수",
                min_value=1,
                max_value=50,
                value=10,
                help="각 분야에서 최신 몇 편까지 확인할지 설정합니다.",
            )
            crawl_delay = st.slider(
                "요청 전 안전 대기 시간 (초)",
                min_value=0,
                max_value=30,
                value=int(DEFAULT_DELAY_SECONDS),
                help="arXiv 권장 크롤링 간격은 15초입니다.",
            )
            skip_duplicates = st.checkbox(
                "이미 저장된 논문(papers.csv) 자동 건너뛰기", value=True
            )

        if st.button("크롤링 시작", type="primary"):
            if not include_ai and not include_vet:
                st.warning("AI 또는 수의학 중 최소 1개 이상 선택해 주세요.")
            else:
                logger = get_crawler_logger(LOG_FILE)
                existing_df = load_combined_papers()
                existing_ids = set(existing_df["arxiv_id"]) if skip_duplicates else set()

                topic_id_map: dict[str, list[str]] = {}
                with st.status("최신 arXiv ID 목록을 수집하는 중...", expanded=True) as status_box:
                    try:
                        if include_ai:
                            st.write("• `cs.AI` 최신 목록 페이지 조회 중...")
                            topic_id_map["AI"] = get_arxiv_ids(
                                DEFAULT_URL, max_results=max_per_topic
                            )
                            st.write(f"  → AI 후보 {len(topic_id_map['AI'])}편 확인")
                        if include_vet:
                            st.write(f"• `{vet_query}` 최신 검색 결과 조회 중...")
                            topic_id_map["수의학"] = get_veterinary_arxiv_ids(
                                query=vet_query.strip() or "veterinary",
                                max_results=max_per_topic,
                            )
                            st.write(f"  → 수의학 후보 {len(topic_id_map['수의학'])}편 확인")
                    except requests.exceptions.HTTPError as exc:
                        code = exc.response.status_code if exc.response is not None else "Unknown"
                        logger.error("UI 목록 수집 HTTP 오류 (status=%s): %s", code, exc)
                        status_box.update(label=f"목록 수집 HTTP 오류 ({code})", state="error")
                        st.error(f"[HTTP 오류] 상태 코드 {code}: {exc}")
                        st.stop()
                    except requests.exceptions.RequestException as exc:
                        logger.error("UI 목록 수집 네트워크 에러: %s", exc)
                        status_box.update(label="목록 수집 네트워크 에러", state="error")
                        st.error(f"[네트워크 에러] {exc}")
                        st.stop()

                    # 중복 계산
                    candidate_topics: dict[str, str] = {}
                    for topic, ids in topic_id_map.items():
                        for raw_id in ids:
                            cid = _normalize_arxiv_id(raw_id)
                            if not cid:
                                continue
                            if cid in candidate_topics:
                                prev = [t for t in candidate_topics[cid].split(", ") if t]
                                if topic not in prev:
                                    candidate_topics[cid] = ", ".join([*prev, topic])
                            else:
                                candidate_topics[cid] = topic

                    total_candidates = len(candidate_topics)
                    new_tasks = [
                        (cid, topic)
                        for cid, topic in candidate_topics.items()
                        if cid not in existing_ids
                    ]
                    skipped_count = total_candidates - len(new_tasks)

                    st.info(
                        f"**{total_candidates}개 중 {skipped_count}개는 이미 있어서 건너뜀** "
                        f"(신규 크롤링 대상: **{len(new_tasks)}개**)"
                    )
                    logger.info(
                        "UI 중복 확인 완료 | 전체 후보=%d편 | 중복 건너뜀=%d편 | 신규 대상=%d편",
                        total_candidates,
                        skipped_count,
                        len(new_tasks),
                    )

                    new_records: list[dict[str, str]] = []
                    err_counts = {"http": 0, "network": 0, "parsing": 0}

                    if new_tasks:
                        progress_bar = st.progress(0.0)
                        progress_msg = st.empty()
                        start_t = time.monotonic()

                        with requests.Session() as session:
                            for idx, (cid, topic) in enumerate(new_tasks, start=1):
                                rem = len(new_tasks) - idx + 1
                                avg_step = (
                                    (crawl_delay + 0.8)
                                    if idx == 1
                                    else (time.monotonic() - start_t) / (idx - 1)
                                )
                                eta_str = _format_duration(rem * avg_step)

                                if crawl_delay > 0:
                                    progress_msg.markdown(
                                        f"`[{idx}/{len(new_tasks)}]` **({topic}) arXiv:{cid}** · "
                                        f"남은 시간: 약 **{eta_str}** · 요청 전 {crawl_delay}초 대기 중..."
                                    )
                                    time.sleep(crawl_delay)
                                else:
                                    progress_msg.markdown(
                                        f"`[{idx}/{len(new_tasks)}]` **({topic}) arXiv:{cid}** 요청 중..."
                                    )

                                try:
                                    paper = crawl_paper_detail(cid, topic=topic, session=session)
                                    for col in SUMMARY_COLUMNS:
                                        paper[col] = ""
                                    new_records.append(paper)
                                    st.write(f"✅ `[{idx}/{len(new_tasks)}]` ({topic}) {paper['title']}")
                                    logger.info(
                                        "크롤링 성공 (%d/%d) | topic=%s | arxiv_id=%s | title=%s",
                                        idx,
                                        len(new_tasks),
                                        topic,
                                        cid,
                                        paper["title"],
                                    )
                                except requests.exceptions.HTTPError as exc:
                                    err_counts["http"] += 1
                                    code = exc.response.status_code if exc.response is not None else "Unknown"
                                    st.warning(f"⚠️ [HTTP 오류 {code}] arXiv:{cid}")
                                    logger.error(
                                        "HTTP 오류 (%d/%d) | topic=%s | arxiv_id=%s | status=%s | detail=%s",
                                        idx,
                                        len(new_tasks),
                                        topic,
                                        cid,
                                        code,
                                        exc,
                                    )
                                except requests.exceptions.RequestException as exc:
                                    err_counts["network"] += 1
                                    st.warning(f"⚠️ [네트워크 에러] arXiv:{cid}: {exc}")
                                    logger.error(
                                        "네트워크 에러 (%d/%d) | topic=%s | arxiv_id=%s | detail=%s",
                                        idx,
                                        len(new_tasks),
                                        topic,
                                        cid,
                                        exc,
                                    )
                                except (PaperParsingError, ValueError, AttributeError, TypeError) as exc:
                                    err_counts["parsing"] += 1
                                    st.warning(f"⚠️ [파싱 오류] arXiv:{cid}: {exc}")
                                    logger.error(
                                        "파싱 오류 (%d/%d) | topic=%s | arxiv_id=%s | detail=%s",
                                        idx,
                                        len(new_tasks),
                                        topic,
                                        cid,
                                        exc,
                                    )

                                progress_bar.progress(idx / len(new_tasks))

                        progress_msg.empty()

                    if new_records:
                        new_df = pd.DataFrame(new_records, columns=ALL_COLUMNS)
                        merged_df = (
                            new_df
                            if existing_df.empty
                            else pd.concat([existing_df, new_df], ignore_index=True)
                        )
                        save_combined_papers(merged_df)
                        logger.info(
                            "CSV 저장 완료 | 신규 저장=%d편 | 누적 총=%d편",
                            len(new_records),
                            len(merged_df),
                        )

                    status_box.update(
                        label=f"크롤링 완료 — 신규 {len(new_records)}편 추가, 중복 {skipped_count}편 건너뜀",
                        state="complete",
                    )

                if sum(err_counts.values()) > 0:
                    st.warning(
                        f"실패 내역 — HTTP 오류: {err_counts['http']}건, "
                        f"네트워크 에러: {err_counts['network']}건, 파싱 오류: {err_counts['parsing']}건"
                    )
                if new_records:
                    st.success(
                        f"신규 논문 {len(new_records)}편을 papers.csv에 저장했습니다. "
                        f"사이드바의 '데이터 새로고침'이나 라이브러리 탭에서 확인하세요."
                    )

    else:
        # 단일 논문 URL / ID 조회 (test_crawler.py 기능)
        st.markdown(
            """
            <div class="apple-panel">
                <div class="section-heading">단일 arXiv 논문 즉시 조회</div>
                <div class="section-desc">
                    arXiv URL 또는 ID를 입력하면 제목·저자·초록·제출일·카테고리·PDF 링크를 추출합니다. (User-Agent: Educational Crawler)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if "single_url_input" not in st.session_state:
            st.session_state["single_url_input"] = "https://arxiv.org/abs/2301.00001"

        q1, q2, q3 = st.columns([3.0, 1.0, 1.2])
        with q1:
            single_input = st.text_input(
                "arXiv URL 또는 ID",
                key="single_url_input",
                placeholder="예: https://arxiv.org/abs/2301.00001 또는 2611.16617",
                label_visibility="collapsed",
            )
        with q2:
            single_topic = st.selectbox(
                "저장 시 분야",
                ["AI", "수의학", "미분류"],
                label_visibility="collapsed",
            )
        with q3:
            fetch_single_clicked = st.button(
                "논문 정보 가져오기", type="primary", width="stretch"
            )

        sample_col1, sample_col2, _ = st.columns([1.2, 1.5, 3.0])
        with sample_col1:
            if st.button("샘플: 2301.00001", width="stretch"):
                st.session_state["single_url_input"] = "https://arxiv.org/abs/2301.00001"
                st.rerun()
        with sample_col2:
            if st.button("수의학 최신 1번 가져오기", width="stretch"):
                try:
                    with st.spinner("수의학 최신 첫 논문 조회 중..."):
                        vet_first = get_veterinary_arxiv_ids(max_results=1)
                    if vet_first:
                        st.session_state["single_url_input"] = (
                            f"https://arxiv.org/abs/{vet_first[0]}"
                        )
                        st.rerun()
                except Exception as exc:
                    st.error(f"수의학 첫 논문 조회 실패: {exc}")

        if fetch_single_clicked and single_input.strip():
            clean_id = _normalize_arxiv_id(single_input)
            target_url = f"https://arxiv.org/abs/{clean_id}"
            with st.spinner(f"{target_url} 파싱 중..."):
                try:
                    info = extract_paper_info(target_url)
                    info["topic"] = single_topic
                    info["url"] = target_url
                    st.session_state["fetched_single_paper"] = info
                    st.session_state.pop("fetched_single_summary", None)
                except Exception as exc:
                    st.error(f"논문 조회 실패: {exc}")

        if "fetched_single_paper" in st.session_state:
            info = st.session_state["fetched_single_paper"]
            st.markdown(
                f"""
                <div class="paper-card" style="margin-top:12px;">
                    <div class="paper-meta-row">
                        {topic_pill_html(info.get('topic', '미분류'))}
                        <span class="meta-text">arXiv:{html.escape(info['arxiv_id'])}</span>
                        <span class="meta-text">· {html.escape(info['submitted_date'])}</span>
                        <span class="meta-text">· {html.escape(info['categories'])}</span>
                    </div>
                    <div class="paper-headline">{html.escape(info['title'])}</div>
                    <div class="paper-orig-title">저자: {html.escape(info['authors'])}</div>
                    <div class="summary-box summary-box-abstract">
                        <div class="summary-box-title title-abstract">초록 (Abstract)</div>
                        <div class="summary-box-body">{html.escape(info['abstract'])}</div>
                    </div>
                    <div class="link-row">
                        <a class="apple-link-btn apple-link-btn-primary" href="{html.escape(info['url'])}" target="_blank">arXiv 페이지 ↗</a>
                        <a class="apple-link-btn" href="{html.escape(info['pdf_url'])}" target="_blank">PDF 열기 ↗</a>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            act1, act2, _ = st.columns([1.3, 1.3, 2.5])
            with act1:
                if st.button("Gemini로 바로 요약하기", type="primary", width="stretch"):
                    if not api_ready:
                        st.error(".env.local에 GEMINI_API_KEY를 설정해 주세요.")
                    else:
                        with st.spinner(f"{DEFAULT_MODEL}로 요약 생성 중..."):
                            try:
                                st.session_state["fetched_single_summary"] = summarize_paper(
                                    title=info["title"], abstract=info["abstract"]
                                )
                            except Exception as exc:
                                st.error(f"요약 실패: {exc}")
            with act2:
                if st.button("라이브러리(CSV)에 추가", width="stretch"):
                    current = load_combined_papers()
                    if info["arxiv_id"] in set(current["arxiv_id"]):
                        st.info("이미 라이브러리에 저장된 논문입니다.")
                    else:
                        sum_res = st.session_state.get("fetched_single_summary", {})
                        new_row = {
                            "topic": info.get("topic", "미분류"),
                            "arxiv_id": info["arxiv_id"],
                            "title": info["title"],
                            "authors": info["authors"],
                            "abstract": info["abstract"],
                            "submitted_date": info["submitted_date"],
                            "categories": info["categories"],
                            "pdf_url": info["pdf_url"],
                            "url": info["url"],
                            "summary_one_line": sum_res.get("summary_one_line", ""),
                            "summary_easy": sum_res.get("summary_easy", ""),
                            "real_world": sum_res.get("real-world", ""),
                            "limitations": sum_res.get("limitations", ""),
                        }
                        updated = pd.concat(
                            [current, pd.DataFrame([new_row], columns=ALL_COLUMNS)],
                            ignore_index=True,
                        )
                        save_combined_papers(updated)
                        st.success("papers.csv 및 papers_with_summary.csv에 저장했습니다.")

            if "fetched_single_summary" in st.session_state:
                s = st.session_state["fetched_single_summary"]
                st.markdown(
                    f"""
                    <div class="paper-card">
                        <div class="paper-meta-row">
                            <span class="pill pill-ai">Gemini 요약</span>
                            <span class="meta-text">한줄 요약 ({len(s['summary_one_line'])}자)</span>
                        </div>
                        <div class="paper-headline">{html.escape(s['summary_one_line'])}</div>
                        {render_summary_blocks_html(s['summary_easy'], s['real-world'], s['limitations'])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ===========================================================================
# TAB 3: AI 요약 스튜디오 (Batch + Custom Single Summarizer)
# ===========================================================================
with tab_summary:
    sum_mode = st.radio(
        "요약 모드",
        ["미요약 논문 일괄 요약 (papers_with_summary.csv)", "직접 입력 · 즉시 요약 테스트"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if not api_ready:
        st.warning(
            "`.env.local` 파일에 `GEMINI_API_KEY`가 설정되어 있지 않습니다. "
            "Google AI Studio에서 키를 발급받아 `.env.local`에 저장해 주세요."
        )

    if sum_mode == "미요약 논문 일괄 요약 (papers_with_summary.csv)":
        pending_df = (
            df_all[~df_all.apply(is_row_summarized, axis=1)]
            if not df_all.empty
            else pd.DataFrame(columns=ALL_COLUMNS)
        )
        st.markdown(
            f"""
            <div class="apple-panel">
                <div class="section-heading">일괄 쉬운 요약 생성</div>
                <div class="section-desc">
                    사용 모델: <strong>{html.escape(DEFAULT_MODEL)}</strong> (현역 최저가 · Free Tier 지원) ·
                    전체 <strong>{total_count}편</strong> 중 완료 <strong>{summarized_count}편</strong>,
                    미요약 <strong>{len(pending_df)}편</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            sum_delay = st.slider(
                "API 요청 간 대기 시간 (초)",
                min_value=0.5,
                max_value=10.0,
                value=float(DEFAULT_SUMMARY_DELAY),
                step=0.5,
            )
        with s_col2:
            overwrite_all = st.checkbox(
                "이미 요약된 논문도 처음부터 다시 요약",
                value=False,
            )

        target_df = df_all if overwrite_all else pending_df
        max_batch = len(target_df)
        if max_batch > 0:
            batch_limit = st.slider(
                "이번에 요약할 최대 논문 수",
                min_value=1,
                max_value=max_batch,
                value=max_batch,
            )
        else:
            batch_limit = 0
            st.success("현재 라이브러리의 모든 논문이 이미 요약되어 있습니다!")

        if st.button(
            f"일괄 요약 시작 ({batch_limit}편)",
            type="primary",
            disabled=(batch_limit == 0 or not api_ready),
        ):
            work_df = load_combined_papers()
            target_indices = [
                idx
                for idx, row in work_df.iterrows()
                if overwrite_all or not is_row_summarized(row)
            ][:batch_limit]

            client = genai.Client(api_key=load_gemini_api_key())
            pbar = st.progress(0.0)
            pmsg = st.empty()
            log_area = st.container()
            start_t = time.monotonic()
            ok_cnt, fail_cnt = 0, 0

            for step, idx in enumerate(target_indices, start=1):
                row = work_df.loc[idx]
                aid = row["arxiv_id"]
                topic = row["topic"]
                rem = len(target_indices) - step + 1
                avg_step = (
                    (sum_delay + 1.5)
                    if step == 1
                    else (time.monotonic() - start_t) / (step - 1)
                )
                pmsg.markdown(
                    f"`[{step}/{len(target_indices)}]` **({topic}) arXiv:{aid}** · "
                    f"남은 시간: 약 **{_format_duration(rem * avg_step)}** · 요약 생성 중..."
                )
                try:
                    res = _summarize_with_retry(
                        title=row["title"],
                        abstract=row["abstract"],
                        client=client,
                        model=DEFAULT_MODEL,
                    )
                    work_df.at[idx, "summary_one_line"] = res["summary_one_line"]
                    work_df.at[idx, "summary_easy"] = res["summary_easy"]
                    work_df.at[idx, "real_world"] = res["real-world"]
                    work_df.at[idx, "limitations"] = res["limitations"]
                    save_combined_papers(work_df)
                    ok_cnt += 1
                    log_area.write(f"✅ `[{step}/{len(target_indices)}]` {aid} — **{res['summary_one_line']}**")
                except Exception as exc:
                    fail_cnt += 1
                    log_area.warning(f"⚠️ `[{step}/{len(target_indices)}]` {aid} 요약 실패: {exc}")

                pbar.progress(step / len(target_indices))
                if step < len(target_indices) and sum_delay > 0:
                    time.sleep(sum_delay)

            pmsg.empty()
            st.success(
                f"일괄 요약 완료! 성공 {ok_cnt}편, 실패 {fail_cnt}편 "
                f"(소요 시간: {_format_duration(time.monotonic() - start_t)})"
            )

    else:
        st.markdown(
            """
            <div class="apple-panel">
                <div class="section-heading">논문 제목 · 초록 직접 요약</div>
                <div class="section-desc">
                    임의의 영문/국문 논문 제목과 초록을 입력하면 20자 이내 한줄 요약, 중학생 눈높이 설명, 현실 적용, 한계점을 고정 JSON 구조로 생성합니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not df_all.empty:
            preset_labels = ["직접 입력하기"] + [
                f"arXiv:{r['arxiv_id']} | {r['title'][:70]}"
                for _, r in df_all.iterrows()
            ]
            chosen_preset = st.selectbox("저장된 논문 불러오기 (선택)", preset_labels)
            if chosen_preset != "직접 입력하기":
                preset_idx = preset_labels.index(chosen_preset) - 1
                default_title = df_all.iloc[preset_idx]["title"]
                default_abstract = df_all.iloc[preset_idx]["abstract"]
            else:
                default_title = ""
                default_abstract = ""
        else:
            default_title = ""
            default_abstract = ""

        input_title = st.text_input("논문 제목", value=default_title, placeholder="논문 제목을 입력하세요")
        input_abstract = st.text_area(
            "논문 초록 (Abstract)",
            value=default_abstract,
            height=180,
            placeholder="논문 초록을 붙여넣으세요",
        )

        if st.button("Gemini로 쉬운 요약 생성", type="primary", disabled=not api_ready):
            if not input_title.strip() or not input_abstract.strip():
                st.warning("제목과 초록을 모두 입력해 주세요.")
            else:
                with st.spinner(f"{DEFAULT_MODEL}로 요약 중..."):
                    try:
                        result = summarize_paper(title=input_title, abstract=input_abstract)
                        st.markdown(
                            f"""
                            <div class="paper-card" style="margin-top:12px;">
                                <div class="paper-meta-row">
                                    <span class="pill pill-ai">{html.escape(DEFAULT_MODEL)}</span>
                                    <span class="meta-text">한줄 요약 길이: {len(result['summary_one_line'])}자</span>
                                </div>
                                <div class="paper-headline">{html.escape(result['summary_one_line'])}</div>
                                {render_summary_blocks_html(result['summary_easy'], result['real-world'], result['limitations'])}
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        with st.expander("반환된 Python 딕셔너리 (JSON) 보기"):
                            st.json(result)
                    except Exception as exc:
                        st.error(f"요약 생성 실패: {exc}")


# ===========================================================================
# TAB 4: 통계 · 로그 (Analytics Charts + Data Table + Crawler Log)
# ===========================================================================
with tab_insights:
    if df_all.empty:
        st.info("통계를 표시할 논문 데이터가 아직 없습니다.")
    else:
        st.markdown(
            """
            <div class="apple-panel">
                <div class="section-heading">논문 통계 및 키워드 분석</div>
                <div class="section-desc">
                    수집된 논문의 분야별 키워드 빈도, 저자 수 분포, 원본 데이터 테이블과 크롤링 로그를 확인할 수 있습니다.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        stat_scope = st.radio(
            "통계 분석 범위",
            ["전체 논문", "AI", "수의학"],
            horizontal=True,
        )
        scope_df = (
            df_all
            if stat_scope == "전체 논문"
            else df_all[df_all["topic"].str.contains(stat_scope, na=False)]
        )
        scope_stats = compute_paper_statistics(scope_df, top_n_keywords=15)

        chart_col1, chart_col2 = st.columns([1.35, 1.0])
        with chart_col1:
            st.markdown("#### 가장 많이 나온 키워드 Top 15")
            kw_data = pd.DataFrame(
                scope_stats["top_keywords"], columns=["키워드", "등장 횟수"]
            )
            if not kw_data.empty:
                bar_color = "#248A3D" if stat_scope == "수의학" else "#0071E3"
                kw_chart = (
                    alt.Chart(kw_data)
                    .mark_bar(cornerRadiusEnd=6, color=bar_color)
                    .encode(
                        x=alt.X("등장 횟수:Q", title="등장 횟수"),
                        y=alt.Y("키워드:N", sort="-x", title=None),
                        tooltip=["키워드", "등장 횟수"],
                    )
                    .properties(height=380)
                    .configure(background="transparent")
                    .configure_view(strokeWidth=0, fill="transparent")
                    .configure_axis(
                        gridColor="rgba(15, 23, 42, 0.07)",
                        domainColor="rgba(15, 23, 42, 0.12)",
                        labelColor="#3A3A3C",
                        titleColor="#515156",
                    )
                )
                st.altair_chart(kw_chart, width="stretch")
            else:
                st.info("표시할 키워드가 없습니다.")

        with chart_col2:
            st.markdown("#### 논문별 저자 수 분포")
            if not scope_df.empty:
                author_df = pd.DataFrame(
                    {
                        "저자 수": scope_df["authors"].map(_count_authors),
                        "분야": scope_df["topic"],
                        "제목": scope_df["title"],
                    }
                )
                author_chart = (
                    alt.Chart(author_df)
                    .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                    .encode(
                        x=alt.X("저자 수:Q", bin=alt.Bin(maxbins=12), title="저자 수 구간"),
                        y=alt.Y("count()", title="논문 수"),
                        color=alt.Color(
                            "분야:N",
                            scale=alt.Scale(
                                domain=["AI", "수의학"],
                                range=["#0071E3", "#34C759"],
                            ),
                            legend=alt.Legend(orient="top", title=None),
                        ),
                        tooltip=[alt.Tooltip("count()", title="논문 수"), "분야"],
                    )
                    .properties(height=380)
                    .configure(background="transparent")
                    .configure_view(strokeWidth=0, fill="transparent")
                    .configure_axis(
                        gridColor="rgba(15, 23, 42, 0.07)",
                        domainColor="rgba(15, 23, 42, 0.12)",
                        labelColor="#3A3A3C",
                        titleColor="#515156",
                    )
                )
                st.altair_chart(author_chart, width="stretch")

        st.markdown("#### 전체 데이터 테이블")
        st.dataframe(
            scope_df[
                [
                    "topic",
                    "arxiv_id",
                    "submitted_date",
                    "summary_one_line",
                    "title",
                    "categories",
                    "pdf_url",
                ]
            ],
            width="stretch",
            hide_index=True,
            column_config={
                "topic": "분야",
                "arxiv_id": "arXiv ID",
                "submitted_date": "제출일",
                "summary_one_line": "한줄 요약",
                "title": "원문 제목",
                "categories": "카테고리",
                "pdf_url": st.column_config.LinkColumn("PDF", display_text="열기 ↗"),
            },
        )

    st.markdown("#### 크롤링 로그 (`crawler.log`)")
    if LOG_FILE.exists():
        log_lines = LOG_FILE.read_text(encoding="utf-8").splitlines()
        recent_logs = "\n".join(reversed(log_lines[-80:]))
        st.code(recent_logs or "(로그가 비어 있습니다)", language="log")
    else:
        st.info("아직 생성된 crawler.log 파일이 없습니다.")
