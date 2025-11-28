"""
Layout Module for Churn Risk Dashboard

This module provides professional, reusable Streamlit UI components for a
three-page dashboard. Design principles: Clean, business-focused, NO emojis.

Pages:
1. Overview & KPIs
2. Risk Analysis
3. Predictions & Scenarios

Author: Churn Risk Dashboard Team
"""

import streamlit as st
from streamlit_echarts import st_echarts
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime


# ============================================================================
# SECTION 1: CONSTANTS & THEME (Professional)
# ============================================================================

# Page names (NO emojis)
PAGES = ['Overview & KPIs', 'Risk Analysis', 'Predictions & Scenarios']

# Professional color scheme - White background with Navy Blue titles
COLORS = {
    'primary': '#003366',      # Navy Blue (for big titles h1)
    'secondary': '#000000',     # Black (for subtitles h2, h3)
    'success': '#27AE60',       # Green
    'warning': '#F39C12',       # Orange
    'danger': '#E74C3C',        # Red
    'info': '#3498DB',          # Blue
    'light_bg': '#FFFFFF',      # Pure white background
    'text': '#000000',          # Black text
    'border': '#E0E0E0'         # Light gray border
}

# Chart heights
CHART_HEIGHTS = {
    'small': 300,
    'medium': 400,
    'large': 500,
    'xlarge': 600
}


# ============================================================================
# SECTION 2: PAGE CONFIGURATION & CSS
# ============================================================================

def page_config():
    """Set initial page configuration."""
    st.set_page_config(
        page_title="Churn Risk Dashboard",
        page_icon="📊",  # Browser tab only
        layout="wide",
        initial_sidebar_state="expanded"
    )


def apply_dashboard_css():
    """Inject custom CSS for professional styling with white background."""
    css = f"""
    <style>
    /* Add top spacing to block container */
    .block-container {{
        padding-top: 1.5rem !important;
    }}
    
    /* Main app background - WHITE */
    .main {{
        background-color: {COLORS['light_bg']};
        padding: 1rem 1rem 1rem 1rem;
    }}
    
    /* Sidebar background - NAVY BLUE */
    section[data-testid="stSidebar"] {{
        background-color: {COLORS['primary']} !important;
    }}
    
    /* Sidebar text - WHITE for contrast on navy */
    section[data-testid="stSidebar"] * {{
        color: white !important;
    }}
    
    /* Sidebar widgets */
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] label {{
        color: white !important;
    }}
    
    /* Sidebar titles and headers */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {{
        color: white !important;
    }}
    
    /* Sidebar buttons */
    section[data-testid="stSidebar"] button {{
        background-color: white !important;
        color: {COLORS['primary']} !important;
        border: none !important;
    }}
    
    section[data-testid="stSidebar"] button:hover {{
        background-color: #f0f0f0 !important;
    }}
    
    /* Sidebar collapse button - BLACK */
    button[kind="header"] {{
        background-color: black !important;
        color: white !important;
        border: none !important;
    }}
    
    button[kind="header"]:hover {{
        background-color: #333333 !important;
    }}
    
    /* Sidebar collapse icon */
    button[kind="header"] svg {{
        color: white !important;
        fill: white !important;
    }}
    
    /* Alternative selectors for sidebar collapse */
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="baseButton-header"],
    .stSidebarCollapseButton,
    button[data-testid="baseButton-header"] {{
        background-color: #003366 !important;
        border-radius: 8px !important;
    }}
    
    [data-testid="collapsedControl"] svg,
    [data-testid="stSidebarCollapseButton"] svg,
    [data-testid="baseButton-header"] svg,
    .stSidebarCollapseButton svg,
    button[data-testid="baseButton-header"] svg {{
        color: white !important;
        fill: white !important;
    }}
    
    /* Overall app background */
    .stApp {{
        background-color: {COLORS['light_bg']};
    }}
    
    /* Ensure side-by-side columns align at top */
    div[data-testid="column"] {{
        align-items: flex-start !important;
        vertical-align: top !important;
    }}
    
    /* Ensure consistent spacing for section headers */
    h2 {{
        margin-top: 0 !important;
        margin-bottom: 0rem !important;
    }}
    
    /* Ensure button selector containers have consistent top margin */
    .element-container:has(button[key*="_btn_"]) {{
        margin-top: 0.25rem !important;
        margin-bottom: 0 !important;
    }}
    
    /* Eliminar espaciado de selectbox en secciones principales */
    .main .stSelectbox {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }}
    
    .main .stSelectbox > label {{
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
        height: 0 !important;
        min-height: 0 !important;
    }}
    
    .element-container:has([data-baseweb="select"]) {{
        margin-top: 0 !important;
        margin-bottom: 0 !important;
    }}
    
    /* Allow small top margin on first element container */
    .main > .element-container:first-child {{
        margin-top: 0.5rem !important;
        padding-top: 0 !important;
    }}
    
    /* Captions - reduce spacing and make visible */
    .stCaption {{
        margin-bottom: 0.25rem !important;
        margin-top: 0 !important;
        padding-bottom: 0 !important;
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    .stCaption p {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Ensure all main content text is black (not sidebar) */
    .main .stMarkdown,
    .main .stMarkdown p,
    .main .stMarkdown * {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Selectbox labels in main content (not sidebar) */
    .main .stSelectbox label,
    .main .stSelectbox > div > label,
    .element-container .stSelectbox label {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Expander content text */
    .main .stExpander,
    .main .stExpander .stMarkdown,
    .main .stExpander .stMarkdown p,
    .main .stExpander .stMarkdown * {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Expander label/button text */
    .main .stExpander label,
    .main .stExpander button,
    .main .stExpander button p,
    .main .stExpander button div,
    .main .stExpander button span,
    .main .stExpander > div,
    .main .stExpander > div > label,
    .main .stExpander > div > button,
    .main [data-testid="stExpander"],
    .main [data-testid="stExpander"] label,
    .main [data-testid="stExpander"] button,
    .main [data-testid="stExpander"] button div,
    .main [data-testid="stExpander"] button span,
    .main [data-testid="stExpander"] > div,
    .main [data-testid="stExpander"] > div > label,
    .main [data-testid="stExpander"] > div > button,
    .main [data-testid="stExpander"] * {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Expander header - ensure visible */
    .main [data-testid="stExpander"] summary,
    .main [data-testid="stExpander"] summary *,
    .main [data-testid="stExpander"] summary span,
    .main [data-testid="stExpander"] summary p,
    .main [data-testid="stExpander"] [data-testid="stExpanderToggleIcon"],
    .main .streamlit-expanderHeader,
    .main .streamlit-expanderHeader * {{
        color: #000000 !important;  /* Black text */
    }}
    
    /* Expander header background */
    .main [data-testid="stExpander"] > details > summary {{
        background-color: #E8E8E8 !important;  /* Light gray background */
        padding: 0.75rem 1rem !important;
        border-radius: 6px !important;
    }}
    
    /* Reduce expander vertical padding */
    .main [data-testid="stExpander"] {{
        margin-bottom: 0.5rem !important;
    }}
    
    /* Spinner text */
    .main .stSpinner,
    .main .stSpinner label,
    .main .stSpinner p,
    .main .stSpinner div,
    .main .stSpinner span,
    .main .stSpinner > div,
    .main .stSpinner > div > label,
    .main .stSpinner > div > span,
    .main [data-testid="stSpinner"],
    .main [data-testid="stSpinner"] label,
    .main [data-testid="stSpinner"] p,
    .main [data-testid="stSpinner"] div,
    .main [data-testid="stSpinner"] span,
    .main [data-testid="stSpinner"] > div,
    .main [data-testid="stSpinner"] > div > label,
    .main [data-testid="stSpinner"] > div > span,
    .main [data-testid="stSpinner"] * {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Write statements and text blocks */
    .main [data-testid="stMarkdownContainer"] p,
    .main [data-testid="stMarkdownContainer"] {{
        color: {COLORS['secondary']} !important;  /* Black text */
    }}
    
    /* Headers - More specific selectors for Streamlit */
    .main h1,
    .stMarkdown h1,
    [data-testid="stMarkdownContainer"] h1 {{
        color: {COLORS['primary']} !important;  /* Navy Blue */
        font-weight: 700 !important;
        font-size: 2.5rem !important;
        margin-bottom: 0.25rem !important; /* Reduced for tighter layout */
        margin-top: 0.5rem !important;
        padding-bottom: 0 !important;
        line-height: 1.1 !important;
    }}
    
    /* Reduce spacing between markdown containers - reduced aggressive margins */
    .main [data-testid="stMarkdownContainer"]:first-of-type,
    .main [data-testid="stMarkdownContainer"]:has(h1) {{
        margin-bottom: -1rem !important; /* Reduced from -4rem to prevent overlaps */
        padding-bottom: 0 !important;
        margin-top: 0 !important;
        padding-top: 0 !important;
    }}
    
    .main [data-testid="stMarkdownContainer"] + [data-testid="stContainer"],
    .main [data-testid="stMarkdownContainer"]:has(h1) + [data-testid="stContainer"],
    .main [data-testid="stMarkdownContainer"]:has(h1) ~ [data-testid="stContainer"],
    .main [data-testid="stMarkdownContainer"]:has(h1) + div,
    .main [data-testid="stMarkdownContainer"]:has(h1) ~ div {{
        margin-top: -1rem !important; /* Reduced from -5rem to prevent overlaps */
        padding-top: 0 !important;
    }}
    
    /* Target filter containers specifically - reduced negative margin to prevent overlaps */
    div[data-testid="stContainer"]:has(select[data-baseweb="select"]),
    div[data-testid="stContainer"]:has([data-baseweb="select"]),
    div[data-testid="stContainer"]:has(.stSelectbox),
    div[data-testid="stContainer"]:has(.stSlider) {{
        margin-top: -0.5rem !important; /* Reduced from -5rem to prevent overlaps */
        padding-top: 0 !important;
    }}
    
    /* Protective spacing for filter section - ensure minimum spacing after h1 headers */
    .main [data-testid="stMarkdownContainer"]:has(h1) ~ div[data-testid="stContainer"]:has(.stSelectbox),
    .main [data-testid="stMarkdownContainer"]:has(h1) ~ div[data-testid="stContainer"]:has(.stSlider),
    .main .element-container:has(h1) ~ .element-container:has(.stSelectbox),
    .main .element-container:has(h1) ~ .element-container:has(.stSlider) {{
        margin-top: 1rem !important; /* Minimum spacing to prevent overlap with header */
        padding-top: 0.5rem !important;
    }}
    
    /* Remove spacing from element containers - reduced negative margin to prevent overlaps */
    .main > .element-container:has(h1) + .element-container,
    .main > .element-container:has(h1) ~ .element-container,
    .main .element-container:has(h1) + .element-container,
    .main .element-container:has(h1) ~ .element-container {{
        margin-top: -1rem !important; /* Reduced from -5rem to prevent overlaps */
        padding-top: 0 !important;
    }}
    
    /* Target any container that comes after a markdown with h1 - reduced negative margin */
    .main [data-testid="stMarkdownContainer"]:has(h1) + *,
    .main [data-testid="stMarkdownContainer"]:has(h1) ~ * {{
        margin-top: -1rem !important; /* Reduced from -5rem to prevent overlaps */
    }}
    
    /* Prevent Streamlit's automatic spacing between elements */
    .stMarkdown + .stMarkdown {{
        margin-top: 0 !important;
    }}
    
    .stMarkdown + div[data-testid="stContainer"] {{
        margin-top: -1.75rem !important;
    }}
    
    /* Eliminate spacing between element containers */
    .main .element-container:has([data-testid="stMarkdownContainer"] h1) {{
        margin-bottom: 0 !important;
        padding-bottom: 0 !important;
    }}
    
    .main .element-container:has([data-testid="stMarkdownContainer"] h1) + .element-container {{
        margin-top: -2rem !important;
        padding-top: 0 !important;
    }}
    
    /* Target the markdown container padding */
    .main [data-testid="stMarkdownContainer"]:has(h1) {{
        padding-bottom: 0 !important;
        margin-bottom: 0 !important;
    }}
    
    /* More aggressive targeting for filter container - removed negative margin */
    .main .element-container:has([data-testid="stContainer"]:has(select)) {{
        margin-top: 0rem !important; /* Changed from -2.5rem to prevent collision */
    }}
    
    .main h2,
    .stMarkdown h2,
    [data-testid="stMarkdownContainer"] h2 {{
        color: {COLORS['primary']} !important;  /* Navy Blue */
        font-weight: 600 !important;
        margin-top: 0.75rem !important; /* Reduced for tighter layout */
        margin-bottom: 0.5rem !important; /* Reduced for tighter layout */
        border-bottom: 2px solid {COLORS['border']} !important;
        padding-bottom: 0.5rem !important;
        font-size: 1.75rem !important;
    }}
    
    .main h3,
    .stMarkdown h3,
    [data-testid="stMarkdownContainer"] h3 {{
        color: {COLORS['secondary']} !important;  /* Black */
        font-weight: 500 !important;
        margin-top: 1.5rem !important;
        margin-bottom: 0.5rem !important;
        font-size: 1.25rem !important;
    }}
    
    /* Metric cards */
    .metric-card {{
        background-color: white;
        padding: 1.5rem;
        border-radius: 8px;
        border: 1px solid {COLORS['border']};
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        text-align: center;
    }}
    
    .metric-card-title {{
        font-size: 0.9rem;
        color: {COLORS['secondary']};
        font-weight: 500;
        margin-bottom: 0.5rem;
    }}
    
    .metric-card-value {{
        font-size: 2rem;
        color: {COLORS['primary']};
        font-weight: 600;
        margin-bottom: 0.25rem;
    }}
    
    .metric-card-delta {{
        font-size: 0.85rem;
        font-weight: 500;
    }}
    
    /* Strategy cards */
    .strategy-card {{
        background-color: white;
        padding: 0.75rem;
        border-radius: 8px;
        border: 2px solid {COLORS['border']};
        box-shadow: 0 2px 6px rgba(0,0,0,0.1);
        margin-bottom: 0.5rem;
        transition: transform 0.2s, box-shadow 0.2s;
    }}
    
    .strategy-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.15);
    }}
    
    .strategy-percentage {{
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
        line-height: 1.2;
    }}
    
    .strategy-title {{
        font-size: 0.85rem;
        color: {COLORS['secondary']};
        font-weight: 500;
        margin-bottom: 0.25rem;
    }}
    
    .strategy-badge {{
        background-color: #F0F0F0;
        padding: 0.25rem 0.75rem;
        border-radius: 12px;
        display: inline-block;
        font-size: 0.85rem;
        color: {COLORS['secondary']};
        margin-bottom: 0.5rem;
    }}
    
    .strategy-bar {{
        height: 8px;
        border-radius: 4px;
        margin-top: 0.25rem;
        background-color: #E0E0E0;
        position: relative;
        overflow: hidden;
    }}
    
    .strategy-bar-fill {{
        height: 100%;
        border-radius: 4px;
        transition: width 0.3s ease;
    }}
    
    .strategy-click-text {{
        font-size: 0.75rem;
        color: #666;
        margin-top: 0.25rem;
        font-style: italic;
    }}
    
    /* Sidebar */
    .css-1d391kg {{
        padding-top: 1rem;
    }}
    
    /* Remove Streamlit branding */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    
    /* Clean dividers */
    hr {{
        margin: 2rem 0;
        border: none;
        border-top: 1px solid {COLORS['border']};
    }}
    
    /* Alert boxes */
    .alert-success {{
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid {COLORS['success']};
    }}
    
    .alert-warning {{
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid {COLORS['warning']};
    }}
    
    .alert-danger {{
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid {COLORS['danger']};
    }}
    
    .alert-info {{
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 4px;
        border-left: 4px solid {COLORS['info']};
    }}
    
    /* Custom radio button styling - Streamlit BaseWeb structure */
    /* Target Streamlit's actual radio button structure using BaseWeb selectors */
    
    /* Hide radio button circles - BaseWeb structure */
    .main [data-baseweb="radio"] input[type="radio"],
    .main [data-baseweb="radio"] input[type="radio"] + span,
    .main [data-baseweb="radio"] span[data-baseweb="radio-mark"],
    .main [role="radio"] input,
    .main [role="radio"] span,
    .main [data-testid="stRadio"] [data-baseweb="radio"] input,
    .main [data-testid="stRadio"] [data-baseweb="radio"] span,
    .main [data-testid="stRadio"] input[type="radio"],
    .main [data-testid="stRadio"] input[type="radio"] + span,
    .main [data-baseweb="radio"] > div > div:first-child,
    .main [role="radio"] > div:first-child,
    .main [data-baseweb="radio"] [data-baseweb="radio-mark"],
    .main [data-testid="stRadio"] [data-baseweb="radio"] > div > div:first-child {{
        display: none !important;
        opacity: 0 !important;
        width: 0 !important;
        height: 0 !important;
        visibility: hidden !important;
        position: absolute !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    
    /* Style radio button labels - force black text */
    .main [data-baseweb="radio"] label,
    .main [role="radio"] label,
    .main [data-testid="stRadio"] label,
    .main [data-baseweb="radio"] > label,
    .main [data-baseweb="radio"] label *,
    .main [role="radio"] label *,
    .main [data-testid="stRadio"] label *,
    .main [data-baseweb="radio"] label span,
    .main [data-baseweb="radio"] label div,
    .main [data-baseweb="radio"] label p {{
        color: #000000 !important;
        background: transparent !important;
        border: none !important;
        padding: 0.5rem 1rem !important;
        margin: 0 !important;
        cursor: pointer !important;
        font-weight: 400 !important;
        font-size: 0.95rem !important;
        display: inline-block !important;
        line-height: 1.5 !important;
        transition: all 0.2s ease !important;
    }}
    
    /* Force black text on all text elements */
    .main [data-baseweb="radio"] *,
    .main [role="radio"] *,
    .main [data-testid="stRadio"] * {{
        color: #000000 !important;
    }}
    
    /* Add | separator between options */
    .main [data-baseweb="radio"]:not(:last-child)::after,
    .main [role="radio"]:not(:last-child)::after,
    .main [data-testid="stRadio"] > div > label:not(:last-child)::after {{
        content: " |" !important;
        color: #ccc !important;
        margin-left: 0.5rem !important;
        margin-right: 0.5rem !important;
        font-weight: 300 !important;
        pointer-events: none !important;
    }}
    
    /* Selected state - dark navy blue text with light background */
    .main [data-baseweb="radio"] input[type="radio"]:checked + label,
    .main [data-baseweb="radio"] input[type="radio"]:checked ~ label,
    .main [role="radio"][aria-checked="true"] label,
    .main [data-baseweb="radio"][aria-checked="true"] label,
    .main [data-testid="stRadio"] input[type="radio"]:checked + label,
    .main [data-testid="stRadio"] input[type="radio"]:checked ~ label {{
        color: #003366 !important;
        font-weight: 700 !important;
        background-color: rgba(0, 51, 102, 0.1) !important;
        border-radius: 4px !important;
    }}
    
    /* Selected state nested elements */
    .main [data-baseweb="radio"] input[type="radio"]:checked + label *,
    .main [data-baseweb="radio"] input[type="radio"]:checked ~ label *,
    .main [role="radio"][aria-checked="true"] label *,
    .main [data-baseweb="radio"][aria-checked="true"] label * {{
        color: #003366 !important;
    }}
    
    /* Hover effect */
    .main [data-baseweb="radio"] label:hover,
    .main [role="radio"] label:hover,
    .main [data-testid="stRadio"] label:hover,
    .main [data-baseweb="radio"]:hover label {{
        background-color: rgba(0, 51, 102, 0.05) !important;
        transition: all 0.2s ease !important;
    }}
    
    /* Radio button container layout */
    .main [data-testid="stRadio"] > div,
    .main [data-baseweb="radio-group"] {{
        display: flex !important;
        gap: 0 !important;
        align-items: center !important;
        flex-wrap: nowrap !important;
        margin: 0 !important;
        padding: 0 !important;
    }}
    
    /* Button selector styling - white background with black text, black on hover with white text */
    .main button[data-testid*="btn"],
    .main button[key*="_btn_"] {{
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #E0E0E0 !important;
        font-weight: 400 !important;
    }}
    
    .main button[data-testid*="btn"]:hover,
    .main button[key*="_btn_"]:hover {{
        background-color: #000000 !important;
        color: #FFFFFF !important;
    }}
    
    /* Ensure button text elements are black normally, white on hover */
    .main button[data-testid*="btn"] *,
    .main button[key*="_btn_"] *,
    .main button[data-testid*="btn"] > div,
    .main button[key*="_btn_"] > div,
    .main button[data-testid*="btn"] > p,
    .main button[key*="_btn_"] > p {{
        color: #000000 !important;
    }}
    
    .main button[data-testid*="btn"]:hover *,
    .main button[key*="_btn_"]:hover *,
    .main button[data-testid*="btn"]:hover > div,
    .main button[key*="_btn_"]:hover > div,
    .main button[data-testid*="btn"]:hover > p,
    .main button[key*="_btn_"]:hover > p {{
        color: #FFFFFF !important;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def get_color_scheme() -> Dict[str, str]:
    """Return dashboard color palette."""
    return COLORS.copy()


# ============================================================================
# SECTION 3: MULTI-PAGE NAVIGATION (Clean)
# ============================================================================

def initialize_session_state():
    """Initialize session state for multi-page dashboard."""
    if 'current_page' not in st.session_state:
        st.session_state.current_page = PAGES[0]
    
    if 'filters' not in st.session_state:
        st.session_state.filters = {
            'model': 'both',
            'segment': None,
            'date_range': None,
            'metric_type': 'churn'
        }
    
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    
    if 'uploaded_file' not in st.session_state:
        st.session_state.uploaded_file = None


def sidebar_page_navigation() -> str:
    """
    Display clean page navigation in sidebar.
    
    Returns:
        str: Selected page name
    """
    st.sidebar.markdown(
        "<h3 style='color: white;'>Navigation</h3>",
        unsafe_allow_html=True
    )
    
    page = st.sidebar.radio(
        "Select Page",
        PAGES,
        index=PAGES.index(st.session_state.current_page),
        label_visibility="collapsed"
    )
    
    st.session_state.current_page = page
    st.sidebar.markdown("---")
    
    return page


def get_current_page() -> str:
    """Get current page name."""
    return st.session_state.get('current_page', PAGES[0])


def set_page(page_name: str):
    """Set current page."""
    if page_name in PAGES:
        st.session_state.current_page = page_name


# ============================================================================
# SECTION 4: HEADERS & DIVIDERS (Professional)
# ============================================================================

def page_header(title: str, subtitle: Optional[str] = None):
    """
    Display main page header - clean, no decorations.
    
    Args:
        title: Page title
        subtitle: Optional subtitle/description
    """
    st.markdown(
        f"<h1 style='color: {COLORS['primary']}; font-weight: 700; font-size: 2.5rem; margin-bottom: 0; margin-top: 1.5rem; padding-bottom: 0; line-height: 1.1;'>{title}</h1>",
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f"<p style='color: {COLORS['secondary']}; font-size: 1.1rem; margin-top: -0.5rem; margin-bottom: 0.5rem;'>{subtitle}</p>", 
            unsafe_allow_html=True
        )


def section_header(title: str, subtitle: Optional[str] = None):
    """
    Display section header.
    
    Args:
        title: Section title
        subtitle: Optional subtitle
    """
    st.markdown(
        f"<h2 style='color: {COLORS['primary']}; font-weight: 600; font-size: 1.75rem; border-bottom: 2px solid {COLORS['border']}; margin-bottom: 1.5rem; padding-bottom: 0.5rem;'>{title}</h2>",
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f"<p style='color: {COLORS['secondary']}; margin-top: -0.5rem;'>{subtitle}</p>",
            unsafe_allow_html=True
        )


def subsection_title(text: str):
    """Display subsection title."""
    st.markdown(
        f"<h3 style='color: {COLORS['secondary']}; font-weight: 500; font-size: 1.25rem;'>{text}</h3>",
        unsafe_allow_html=True
    )


def divider():
    """Display horizontal line separator."""
    st.markdown("---")


# ============================================================================
# SECTION 5: KPI METRIC CARDS (Clean, No Icons)
# ============================================================================

def metric_card(
    title: str,
    value: Any,
    delta: Optional[str] = None,
    delta_color: Optional[str] = None
):
    """
    Display single KPI metric card - clean design, no icons.
    
    Args:
        title: Metric title
        value: Metric value
        delta: Change indicator (e.g., "↑ 2.3%" or "↓ 1.5%")
        delta_color: Color for delta ('success', 'danger', None)
    """
    # Format value
    if isinstance(value, (int, float)):
        if value >= 1000:
            formatted_value = f"{value:,}"
        else:
            formatted_value = f"{value:.2f}" if isinstance(value, float) else str(value)
    else:
        formatted_value = str(value)
    
    # Delta color
    if delta:
        if delta_color == 'success':
            delta_style = f"color: {COLORS['success']};"
        elif delta_color == 'danger':
            delta_style = f"color: {COLORS['danger']};"
        else:
            delta_style = f"color: {COLORS['secondary']};"
        
        delta_html = f"<div class='metric-card-delta' style='{delta_style}'>{delta}</div>"
    else:
        delta_html = ""
    
    # Determine value color based on context
    if delta_color == 'success':
        value_color = COLORS['success']  # Green
    elif delta_color == 'danger':
        value_color = COLORS['danger']  # Red
    else:
        value_color = COLORS['text']  # Black (neutral)
    
    # Card HTML with inline styles - blue title, contextual value color
    card_html = f"""
    <div class="metric-card">
        <div class="metric-card-title" style="color: {COLORS['primary']};">{title}</div>
        <div class="metric-card-value" style="color: {value_color};">{formatted_value}</div>
        {delta_html}
    </div>
    """
    
    st.markdown(card_html, unsafe_allow_html=True)


def kpi_summary_cards(stats_dict: Dict[str, Any]):
    """
    Display 4 KPI cards in a row from statistics dictionary.
    
    Args:
        stats_dict: Dictionary with keys: total_users, predicted_safe, 
                    predicted_at_risk, churn_status_percentage
    """
    cols = st.columns(4)
    
    with cols[0]:
        metric_card(
            "Total Users",
            stats_dict.get('total_users', 0),
            delta=None,
            delta_color=None  # Black - neutral
        )
    
    with cols[1]:
        metric_card(
            "Safe Users",
            stats_dict.get('predicted_safe', 0),
            delta=None,
            delta_color='success'  # Green - good
        )
    
    with cols[2]:
        metric_card(
            "At-Risk Users",
            stats_dict.get('predicted_at_risk', 0),
            delta=None,
            delta_color='danger'  # Red - bad
        )
    
    with cols[3]:
        churn_status_pct = stats_dict.get('churn_status_percentage', 0)
        metric_card(
            "Churn Status %",
            f"{churn_status_pct:.2f}%",
            delta=None,
            delta_color='danger' if churn_status_pct > 30 else 'success'
        )


def metric_row(metrics: List[Dict[str, Any]]):
    """
    Display custom row of metrics.
    
    Args:
        metrics: List of dicts with keys: title, value, delta, delta_color
    """
    cols = st.columns(len(metrics))
    
    for i, metric in enumerate(metrics):
        with cols[i]:
            metric_card(
                metric['title'],
                metric['value'],
                metric.get('delta'),
                metric.get('delta_color')
            )


def strategy_card(
    percentage: str,
    title: str,
    description: Optional[str] = None,
    badge_text: Optional[str] = None,
    color: str = COLORS['primary'],
    bar_percentage: float = 0,
    clickable: bool = True,
    compact: bool = False
):
    """
    Display a strategy card with percentage, title, description, and progress bar.
    
    Args:
        percentage: Percentage to display (e.g., "75%", "+2%", "+20%")
        title: Main title text
        description: Optional description text below title
        badge_text: Optional badge text (e.g., "Tier Filter")
        color: Color for percentage and progress bar (hex code)
        bar_percentage: Percentage for progress bar (0-100)
        clickable: Whether to show "Click to view" text
        compact: Whether to use compact styling
    """
    # Ensure bar_percentage is in valid range
    bar_percentage = max(0, min(100, bar_percentage))
    
    # Build card HTML
    badge_html = ""
    if badge_text:
        badge_html = f'<div style="background-color: #F0F0F0; padding: 0.15rem 0.5rem; border-radius: 8px; display: inline-block; font-size: 0.7rem; color: #666; margin-bottom: 0.15rem;">{badge_text}</div>'
    
    description_html = ""
    if description:
        description_html = f'<div style="font-size: 0.75rem; color: {COLORS["secondary"]}; margin-bottom: 0.15rem;">{description}</div>'
    
    # Compact vs regular sizing
    if compact:
        padding = "0.6rem 0.8rem"
        pct_size = "1.6rem"
        title_size = "0.85rem"
        bar_height = "4px"
        margin_bottom = "0.4rem"
    else:
        padding = "1rem"
        pct_size = "2.2rem"
        title_size = "0.95rem"
        bar_height = "8px"
        margin_bottom = "0.6rem"
    
    # Card HTML with inline styles - fixed height to stretch cards evenly
    card_height = "85px" if compact else "100px"
    
    card_html = f"""
    <div style="background-color: white; padding: {padding}; border-radius: 6px; border: 1px solid {COLORS['border']}; margin-bottom: {margin_bottom}; box-shadow: 0 1px 3px rgba(0,0,0,0.08); height: {card_height}; display: flex; flex-direction: column; justify-content: center;">
        <div style="font-size: {pct_size}; font-weight: 700; color: {color}; line-height: 1.2; margin-bottom: 0.15rem;">{percentage}</div>
        <div style="font-size: {title_size}; color: {COLORS['secondary']}; font-weight: 500;">{title}</div>
        {description_html}
        {badge_html}
    </div>
    """
    
    st.markdown(card_html, unsafe_allow_html=True)


# ============================================================================
# SECTION 6: CHART CONTAINERS (Clean)
# ============================================================================

def chart_container(
    title: str,
    chart_options: Dict,
    height: int = 400,
    subtitle: Optional[str] = None
):
    """
    Display chart with clean title.
    
    Args:
        title: Chart title
        chart_options: ECharts options dict
        height: Chart height in pixels
        subtitle: Optional subtitle/description
    """
    # Explicitly set title color to black to ensure visibility
    st.markdown(
        f"<p style='color: {COLORS['secondary']}; font-weight: bold; font-size: 1.1rem; margin-bottom: 0.5rem;'><strong>{title}</strong></p>",
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f"<p style='color: {COLORS['secondary']}; font-size: 0.9rem; margin-top: -0.5rem; margin-bottom: 0.5rem;'>{subtitle}</p>", 
            unsafe_allow_html=True
        )
    
    st_echarts(options=chart_options, height=f"{height}px")


def full_width_chart(title: str, chart_options: Dict, height: int = 500):
    """Display full-width chart."""
    chart_container(title, chart_options, height)


def two_column_charts(
    chart1_title: str,
    chart1_options: Dict,
    chart2_title: str,
    chart2_options: Dict,
    height: int = 400
):
    """
    Display two charts side by side.
    
    Args:
        chart1_title: Title for first chart
        chart1_options: ECharts options for first chart
        chart2_title: Title for second chart
        chart2_options: ECharts options for second chart
        height: Chart height
    """
    cols = st.columns(2)
    
    with cols[0]:
        chart_container(chart1_title, chart1_options, height)
    
    with cols[1]:
        chart_container(chart2_title, chart2_options, height)


def three_column_charts(
    titles: List[str],
    chart_options_list: List[Dict],
    height: int = 350
):
    """
    Display three charts in a row.
    
    Args:
        titles: List of 3 titles
        chart_options_list: List of 3 chart options dicts
        height: Chart height
    """
    if len(titles) != 3 or len(chart_options_list) != 3:
        st.error("three_column_charts requires exactly 3 charts")
        return
    
    cols = st.columns(3)
    
    for i in range(3):
        with cols[i]:
            chart_container(titles[i], chart_options_list[i], height)


def tabbed_charts(chart_dict: Dict[str, Dict]):
    """
    Display multiple charts in tabs.
    
    Args:
        chart_dict: Dict with tab_name: chart_options
    """
    tabs = st.tabs(list(chart_dict.keys()))
    
    for i, (tab_name, chart_options) in enumerate(chart_dict.items()):
        with tabs[i]:
            st_echarts(options=chart_options, height="400px")


# ============================================================================
# SECTION 7: FILE UPLOAD & DATA LOADING
# ============================================================================

def file_uploader_section() -> Optional[Any]:
    """
    File upload interface - minimal, low-key version.
    
    Returns:
        Uploaded file object or None
    """
    # Compact expander for data source
    with st.expander("📁 Data Source", expanded=False):
        use_sample = st.checkbox("Use sample data", value=True)
        
        if use_sample:
            st.caption("Using default sample data from ReferenceFiles/")
            return None
        else:
            uploaded_file = st.file_uploader(
                "Upload your data file",
                type=['csv', 'parquet'],
                help="Upload a CSV or Parquet file with user data"
            )
            
            if uploaded_file:
                st.caption(f"✓ {uploaded_file.name}")
            
            return uploaded_file


def data_preview_table(df: pd.DataFrame, n_rows: int = 5):
    """
    Show preview of uploaded data.
    
    Args:
        df: DataFrame to preview
        n_rows: Number of rows to show
    """
    st.markdown(f"**Data Preview** (showing first {n_rows} rows)")
    st.dataframe(df.head(n_rows), use_container_width=True)


def loading_spinner(message: str = "Loading..."):
    """Return Streamlit spinner context manager."""
    return st.spinner(message)


# ============================================================================
# SECTION 8: SIDEBAR COMPONENTS (Professional)
# ============================================================================

def sidebar_title():
    """Display dashboard title in sidebar."""
    st.sidebar.markdown(
        "<h2 style='color: white; text-align: center; margin-bottom: 0;'>Churn Risk Dashboard</h2>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<p style='color: white; text-align: center; font-size: 0.9rem; margin-top: 0.25rem;'><strong>Predictive Analytics Platform</strong></p>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown("---")


def sidebar_filters():
    """Display filter controls in sidebar."""
    # Simplified - no filters displayed
    # Set default model if not set
    if 'model' not in st.session_state.filters:
        st.session_state.filters['model'] = 'both'
    
    return st.session_state.filters


def sidebar_info():
    """Display info section in sidebar."""
    # Simplified - no About section
    pass


def sidebar_data_source_info(data_path: str, transaction_file_path: str, df: pd.DataFrame):
    """Display data source information in sidebar."""
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<h3 style='color: white;'>Data Source</h3>",
        unsafe_allow_html=True
    )
    
    # Get file name from path
    file_name = Path(data_path).name
    
    # Get file modification date
    try:
        file_path = Path(data_path)
        if file_path.exists():
            mod_time = file_path.stat().st_mtime
            mod_date = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M")
        else:
            mod_date = "Unknown"
    except Exception:
        mod_date = "Unknown"
    
    # Display file info
    st.sidebar.markdown(
        f"<p style='color: white; font-size: 0.9rem; margin-bottom: 0.5rem;'><strong>File:</strong> {file_name}</p>",
        unsafe_allow_html=True
    )
    
    # Display dates
    st.sidebar.markdown(
        f"<p style='color: white; font-size: 0.85rem; margin-bottom: 0.25rem;'>Latest data: {mod_date}</p>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        f"<p style='color: white; font-size: 0.85rem; margin-bottom: 0.5rem;'>Latest upload: {mod_date}</p>",
        unsafe_allow_html=True
    )
    
    # Display user count
    st.sidebar.markdown(
        f"<p style='color: white; font-size: 0.9rem; margin-bottom: 0.5rem;'><strong>{len(df):,} users analyzed</strong></p>",
        unsafe_allow_html=True
    )
    
    # Lowkey transaction file mention
    try:
        trans_path = Path(transaction_file_path)
        if trans_path.exists():
            file_size_mb = trans_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:
                trans_status = f"{file_size_mb:.0f}MB (large file)"
            else:
                trans_status = "Available"
        else:
            trans_status = "Not found"
    except Exception:
        trans_status = "Unknown"
    
    st.sidebar.caption(f"Transaction data: {trans_status}")


def page_data_source_info(data_path: str, transaction_file_path: str, df: pd.DataFrame):
    """Display data source information in main page (minimalist style)."""
    # Get file name from path
    file_name = Path(data_path).name
    
    # Get file modification date
    try:
        file_path = Path(data_path)
        if file_path.exists():
            mod_time = file_path.stat().st_mtime
            mod_date = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M")
        else:
            mod_date = "Unknown"
    except Exception:
        mod_date = "Unknown"
    
    # Get transaction file status
    try:
        trans_path = Path(transaction_file_path)
        if trans_path.exists():
            file_size_mb = trans_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:
                trans_status = f"{file_size_mb:.0f}MB (large file)"
            else:
                trans_status = "Available"
        else:
            trans_status = "Not found"
    except Exception:
        trans_status = "Unknown"
    
    # Display file info (minimalist, black text, small font)
    st.markdown(
        f"<p style='color: #000000; font-size: 0.85rem; margin-bottom: 0.25rem;'><strong>File:</strong> {file_name}</p>",
        unsafe_allow_html=True
    )
    
    # Display dates
    st.markdown(
        f"<p style='color: #000000; font-size: 0.8rem; margin-bottom: 0.15rem;'>Latest data: {mod_date}</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<p style='color: #000000; font-size: 0.8rem; margin-bottom: 0.5rem;'>Latest upload: {mod_date}</p>",
        unsafe_allow_html=True
    )
    
    # Display user count
    st.markdown(
        f"<p style='color: #000000; font-size: 0.85rem; margin-bottom: 0.5rem;'><strong>{len(df):,} users analyzed</strong></p>",
        unsafe_allow_html=True
    )
    
    # Transaction data mention (lowkey)
    st.markdown(
        f"<p style='color: #666666; font-size: 0.75rem; margin-bottom: 0;'>Transaction data: {trans_status}</p>",
        unsafe_allow_html=True
    )


def page_footer_data_source(data_path: str, transaction_file_path: str, df: pd.DataFrame, uploaded_file: Optional[Any] = None):
    """Display minimal data source information at the bottom of the page."""
    st.markdown("<hr style='margin: 2rem 0 1rem 0; border: none; border-top: 1px solid #E0E0E0;'>", unsafe_allow_html=True)
    
    # Get file name from path
    file_name = Path(data_path).name
    
    # Get file modification date
    try:
        file_path = Path(data_path)
        if file_path.exists():
            mod_time = file_path.stat().st_mtime
            mod_date = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M")
        else:
            mod_date = "Unknown"
    except Exception:
        mod_date = "Unknown"
    
    # Get transaction file status
    try:
        trans_path = Path(transaction_file_path)
        if trans_path.exists():
            file_size_mb = trans_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:
                trans_status = f"{file_size_mb:.0f}MB"
            else:
                trans_status = "Available"
        else:
            trans_status = "Not found"
    except Exception:
        trans_status = "Unknown"
    
    # Create compact layout with columns
    col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
    
    with col1:
        st.markdown(
            f"<p style='color: #000000; font-size: 0.7rem; margin: 0;'>Data source: <strong>{file_name}</strong></p>",
            unsafe_allow_html=True
        )
    
    with col2:
        st.markdown(
            f"<p style='color: #000000; font-size: 0.7rem; margin: 0;'>Latest: {mod_date}</p>",
            unsafe_allow_html=True
        )
    
    with col3:
        st.markdown(
            f"<p style='color: #000000; font-size: 0.7rem; margin: 0;'>{len(df):,} users</p>",
            unsafe_allow_html=True
        )
    
    with col4:
        # Minimal file uploader option
        with st.expander("Change", expanded=False):
            new_file = st.file_uploader(
                "Upload new file",
                type=['csv', 'parquet'],
                help="Upload a CSV or Parquet file",
                key="footer_file_uploader"
            )
            if new_file:
                st.caption(f"✓ {new_file.name}")
                # Note: The file would need to be handled in the main function
                return new_file
    
    # Transaction data mention (very lowkey)
    st.markdown(
        f"<p style='color: #666666; font-size: 0.65rem; margin-top: 0.25rem; margin-bottom: 0;'>Transaction data: {trans_status}</p>",
        unsafe_allow_html=True
    )
    
    return None


def render_page_footer_data_source(data_path: str, transaction_file_path: str, df: pd.DataFrame):
    """
    Consolidated footer component that combines file upload expander and data source info.
    Separated from main content by a visible horizontal line.
    """
    # Add visible horizontal divider at the top
    st.markdown("<hr style='margin: 2rem 0 1rem 0; border: none; border-top: 2px solid #E0E0E0;'>", unsafe_allow_html=True)
    
    # Get file info first
    file_name = Path(data_path).name
    
    # Get file modification date
    try:
        file_path = Path(data_path)
        if file_path.exists():
            mod_time = file_path.stat().st_mtime
            mod_date = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M")
        else:
            mod_date = "Unknown"
    except Exception:
        mod_date = "Unknown"
    
    # Get transaction file status
    try:
        trans_path = Path(transaction_file_path)
        if trans_path.exists():
            file_size_mb = trans_path.stat().st_size / (1024 * 1024)
            if file_size_mb > 100:
                trans_status = f"{file_size_mb:.0f}MB (large file)"
            else:
                trans_status = "Available"
        else:
            trans_status = "Not found"
    except Exception:
        trans_status = "Unknown"
    
    # Use container with border styling
    with st.container(border=True):
        # Use columns for layout: info columns + expander
        col1, col2, col3, col4, col5 = st.columns([1.2, 1.2, 1, 1.2, 1.2])
        
        with col1:
            st.markdown(f"""
                <span style="color: #666; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.5px;">Source File</span>
                <p style="color: #000; font-size: 0.85rem; font-weight: 600; margin: 0.1rem 0 0 0;">{file_name}</p>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
                <span style="color: #666; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.5px;">Last Updated</span>
                <p style="color: #000; font-size: 0.85rem; margin: 0.1rem 0 0 0;">{mod_date}</p>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
                <span style="color: #666; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.5px;">Users Analyzed</span>
                <p style="color: #003366; font-size: 0.85rem; font-weight: 600; margin: 0.1rem 0 0 0;">{len(df):,}</p>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
                <span style="color: #666; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.5px;">Transaction Data</span>
                <p style="color: #666; font-size: 0.85rem; margin: 0.1rem 0 0 0;">{trans_status}</p>
            """, unsafe_allow_html=True)
        
        with col5:
            # Data Source expander inside the card
            with st.expander("📁 Change Source", expanded=False):
                use_sample = st.checkbox("Use sample data", value=True, key="page1_use_sample")
                
                if use_sample:
                    st.caption("Using default sample data")
                    if 'page1_uploaded_file' in st.session_state:
                        del st.session_state.page1_uploaded_file
                else:
                    uploaded_file = st.file_uploader(
                        "Upload file",
                        type=['csv', 'parquet'],
                        help="Upload a CSV or Parquet file",
                        key="page1_file_uploader"
                    )
                    
                    if uploaded_file:
                        st.caption(f"✓ {uploaded_file.name}")
                        st.session_state.page1_uploaded_file = uploaded_file
                        if 'page1_file_processed' not in st.session_state:
                            st.session_state.page1_file_processed = False
                        if not st.session_state.page1_file_processed:
                            st.rerun()


# ============================================================================
# SECTION 9: DATA TABLES (Professional)
# ============================================================================

def styled_dataframe(
    df: pd.DataFrame,
    title: Optional[str] = None,
    max_rows: Optional[int] = None
):
    """
    Display formatted dataframe.
    
    Args:
        df: DataFrame to display
        title: Optional title
        max_rows: Maximum rows to show
    """
    # Add CSS for white background, black text, sharp corners
    st.markdown("""
    <style>
    /* White background, black text, sharp corners for dataframe */
    .stDataFrame > div > div > div {
        background-color: #FFFFFF !important;
        border-radius: 0 !important;
    }
    .stDataFrame th {
        background-color: #F5F5F5 !important;
        color: #000000 !important;
        border: 1px solid #CCCCCC !important;
    }
    .stDataFrame td {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #CCCCCC !important;
    }
    [data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
        border-radius: 0 !important;
    }
    [data-testid="stDataFrame"] * {
        border-radius: 0 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    
    if title:
        # Explicitly set title color to black to ensure visibility
        st.markdown(
            f"<p style='color: {COLORS['secondary']}; font-weight: bold; font-size: 1.1rem; margin-bottom: 0.5rem;'><strong>{title}</strong></p>",
            unsafe_allow_html=True
        )
    
    display_df = df.head(max_rows) if max_rows else df
    st.dataframe(display_df, use_container_width=True)


def top_n_table(
    df: pd.DataFrame,
    column: str,
    n: int = 10,
    ascending: bool = False,
    title: Optional[str] = None
):
    """
    Show top/bottom N rows sorted by column.
    
    Args:
        df: DataFrame
        column: Column to sort by
        n: Number of rows
        ascending: Sort order
        title: Optional title
    """
    sorted_df = df.nlargest(n, column) if not ascending else df.nsmallest(n, column)
    styled_dataframe(sorted_df, title)


def paginated_table(df: pd.DataFrame, rows_per_page: int = 20):
    """
    Display paginated table.
    
    Args:
        df: DataFrame to display
        rows_per_page: Rows per page
    """
    total_pages = len(df) // rows_per_page + (1 if len(df) % rows_per_page > 0 else 0)
    
    page = st.number_input(
        f"Page (1-{total_pages})",
        min_value=1,
        max_value=total_pages,
        value=1
    )
    
    start_idx = (page - 1) * rows_per_page
    end_idx = start_idx + rows_per_page
    
    st.dataframe(df.iloc[start_idx:end_idx], use_container_width=True)


# ============================================================================
# SECTION 10: ALERTS & NOTIFICATIONS (Clean, No Icons)
# ============================================================================

def success_message(text: str):
    """Display success message - green, no icon."""
    st.markdown(f"<div class='alert-success'>{text}</div>", unsafe_allow_html=True)


def warning_message(text: str):
    """Display warning message - yellow, no icon."""
    st.markdown(f"<div class='alert-warning'>{text}</div>", unsafe_allow_html=True)


def error_message(text: str):
    """Display error message - red, no icon."""
    st.markdown(f"<div class='alert-danger'>{text}</div>", unsafe_allow_html=True)


def info_message(text: str):
    """Display info message - blue, no icon."""
    st.markdown(f"<div class='alert-info'>{text}</div>", unsafe_allow_html=True)


# ============================================================================
# SECTION 11: INTERACTIVE CONTROLS
# ============================================================================

def model_selector() -> str:
    """
    Model selection widget.
    
    Returns:
        Selected model: 'both', 'xgboost', or 'neural_network'
    """
    model = st.selectbox(
        "Select Model",
        options=['both', 'xgboost', 'neural_network'],
        format_func=lambda x: {
            'both': 'Both Models',
            'xgboost': 'XGBoost',
            'neural_network': 'Neural Network'
        }[x]
    )
    return model


def date_range_selector() -> Tuple[Any, Any]:
    """
    Date range selection.
    
    Returns:
        Tuple of (start_date, end_date)
    """
    col1, col2 = st.columns(2)
    
    with col1:
        start_date = st.date_input("Start Date")
    
    with col2:
        end_date = st.date_input("End Date")
    
    return start_date, end_date


def segment_filter(options: List[str], default: Optional[List[str]] = None) -> List[str]:
    """
    Multi-select filter for segments.
    
    Args:
        options: List of segment options
        default: Default selected options
        
    Returns:
        List of selected segments
    """
    selected = st.multiselect(
        "Filter by Segment",
        options=options,
        default=default
    )
    return selected


def metric_selector(options: List[str], default: int = 0) -> str:
    """
    Metric type selector.
    
    Args:
        options: List of metric options
        default: Default index
        
    Returns:
        Selected metric
    """
    metric = st.selectbox("Select Metric", options=options, index=default)
    return metric


# ============================================================================
# SECTION 12: LAYOUT UTILITIES
# ============================================================================

def create_columns(widths: List[float]) -> List:
    """
    Create columns with custom widths.
    
    Args:
        widths: List of width ratios (e.g., [2, 1] for 2:1 ratio)
        
    Returns:
        List of column objects
    """
    return st.columns(widths)


def card_wrapper(content: str, padding: str = "1rem"):
    """
    Generic card container with custom content.
    
    Args:
        content: HTML content
        padding: Padding value
    """
    card_html = f"""
    <div style="
        background-color: white;
        padding: {padding};
        border-radius: 8px;
        border: 1px solid {COLORS['border']};
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    ">
        {content}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def vertical_space(lines: int = 1):
    """Add vertical spacing."""
    for _ in range(lines):
        st.write("")


def horizontal_line():
    """Add horizontal separator."""
    st.markdown("---")


# ============================================================================
# MAIN (FOR TESTING)
# ============================================================================

if __name__ == "__main__":
    # Test components
    st.set_page_config(page_title="Layout Test", layout="wide")
    apply_dashboard_css()
    initialize_session_state()
    
    # Test navigation
    sidebar_title()
    page = sidebar_page_navigation()
    sidebar_filters()
    sidebar_info()
    
    # Test page content
    page_header("Test Page", "Testing layout components")
    
    # Test KPI cards
    test_stats = {
        'total_users': 872249,
        'predicted_safe': 576080,
        'predicted_at_risk': 296169,
        'at_risk_percentage': 33.94
    }
    kpi_summary_cards(test_stats)
    
    vertical_space(2)
    
    # Test section header
    section_header("Test Section", "This is a test section")
    
    # Test alerts
    success_message("This is a success message")
    vertical_space()
    warning_message("This is a warning message")
    vertical_space()
    error_message("This is an error message")
    vertical_space()
    info_message("This is an info message")
    
    vertical_space(2)
    divider()
    
    st.write(f"Current page: **{page}**")
    st.write("Layout components test complete - NO EMOJIS!")

