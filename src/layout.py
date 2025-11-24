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
    /* Main app background - WHITE */
    .main {{
        background-color: {COLORS['light_bg']};
        padding: 1rem;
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
    [data-testid="collapsedControl"] {{
        background-color: black !important;
    }}
    
    [data-testid="collapsedControl"] svg {{
        color: white !important;
        fill: white !important;
    }}
    
    /* Overall app background */
    .stApp {{
        background-color: {COLORS['light_bg']};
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
        margin-bottom: 0.25rem !important;
        margin-top: 0 !important;
    }}
    
    .main h2,
    .stMarkdown h2,
    [data-testid="stMarkdownContainer"] h2 {{
        color: {COLORS['secondary']} !important;  /* Black */
        font-weight: 600 !important;
        margin-top: 0.5rem !important;
        margin-bottom: 0.75rem !important;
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
        f"<h1 style='color: {COLORS['primary']}; font-weight: 700; font-size: 2.5rem; margin-bottom: 0.25rem; margin-top: 0;'>{title}</h1>",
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
        f"<h2 style='color: {COLORS['secondary']}; font-weight: 600; font-size: 1.75rem; border-bottom: 2px solid {COLORS['border']}; padding-bottom: 0.5rem;'>{title}</h2>",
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
    
    # Card HTML with inline styles for guaranteed color display
    card_html = f"""
    <div class="metric-card">
        <div class="metric-card-title" style="color: {COLORS['secondary']};">{title}</div>
        <div class="metric-card-value" style="color: {COLORS['primary']};">{formatted_value}</div>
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
            delta=None
        )
    
    with cols[1]:
        metric_card(
            "Safe Users",
            stats_dict.get('predicted_safe', 0),
            delta=None
        )
    
    with cols[2]:
        metric_card(
            "At-Risk Users",
            stats_dict.get('predicted_at_risk', 0),
            delta=None,
            delta_color='danger'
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
    clickable: bool = True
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
    """
    # Ensure bar_percentage is in valid range
    bar_percentage = max(0, min(100, bar_percentage))
    
    # Build card HTML
    badge_html = ""
    if badge_text:
        badge_html = f'<div class="strategy-badge">{badge_text}</div>'
    
    description_html = ""
    if description:
        description_html = f'<div class="strategy-title">{description}</div>'
    
    click_text_html = ""
    if clickable:
        click_text_html = '<div class="strategy-click-text">Click to view</div>'
    
    # Card HTML with inline styles for color
    bar_fill_html = f'<div class="strategy-bar-fill" style="width: {bar_percentage}%; background-color: {color};"></div>'
    card_html = f"""
    <div class="strategy-card">
        <div class="strategy-percentage" style="color: {color};">{percentage}</div>
        <div class="strategy-title" style="color: {COLORS['secondary']};">{title}</div>
        {description_html}
        {badge_html}
        <div class="strategy-bar">{bar_fill_html}</div>
        {click_text_html}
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
    st.sidebar.markdown(
        "<h3 style='color: white;'>Filters</h3>",
        unsafe_allow_html=True
    )
    
    # Model selector
    model = st.sidebar.selectbox(
        "Model Selection",
        options=['both', 'xgboost', 'neural_network'],
        format_func=lambda x: {
            'both': 'Both Models',
            'xgboost': 'XGBoost Only',
            'neural_network': 'Neural Network Only'
        }[x],
        index=0
    )
    st.session_state.filters['model'] = model
    
    # Segment filter (optional)
    segment_options = ['All', 'Tier 1', 'Tier 2', 'Tier 3']
    segment = st.sidebar.multiselect(
        "User Segment",
        options=segment_options,
        default=['All']
    )
    st.session_state.filters['segment'] = segment if 'All' not in segment else None
    
    # Metric selector (for geographic map)
    metric_type = st.sidebar.selectbox(
        "Geographic Metric",
        options=['churn', 'amount', 'transactions', 'risk'],
        format_func=lambda x: x.title(),
        index=0
    )
    st.session_state.filters['metric_type'] = metric_type
    
    st.sidebar.markdown("---")
    
    return st.session_state.filters


def sidebar_info():
    """Display info section in sidebar."""
    st.sidebar.markdown(
        "<h3 style='color: white;'>About</h3>",
        unsafe_allow_html=True
    )
    st.sidebar.markdown(
        "<div style='background-color: rgba(255,255,255,0.1); padding: 1rem; border-radius: 0.5rem; color: white;'>"
        "This dashboard provides churn risk analysis and predictions using machine learning models."
        "</div>",
        unsafe_allow_html=True
    )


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

