import streamlit as st
import pandas as pd
from pathlib import Path
from src.data_loader import load_transaction_data, calculate_current_churn_status
from src.inference import predict_churn
from src.plots import (plot_risk_distribution_bar, plot_geographic_map, get_user_statistics,
                       plot_user_risk_analysis, plot_churn_segmentation, plot_churn_tendency_with_strategies,
                       plot_monthly_churn_increase, plot_current_churn_status_pie, plot_churn_trend_with_predictions)

def get_prob_col(df): return 'xgb_probability' if 'xgb_probability' in df.columns else 'churn_probability'
def get_pred_col(df): return 'xgb_prediction' if 'xgb_prediction' in df.columns else 'churn_prediction'

def render_filters(df, trans_df):
    states = df['state'].unique().tolist() if 'state' in df.columns else []
    sel_states = st.multiselect("States:", states, key="state_filter")
    df_f = df[df['state'].isin(sel_states)] if sel_states else df.copy()
    trans_f = trans_df[trans_df['id_user'].isin(df_f['id_user'])] if trans_df is not None and sel_states and 'id_user' in trans_df.columns else trans_df
    return df_f, trans_f

def render_overview(df, trans_df):
    st.header("📊 Overview & KPIs")
    df_f, trans_f = render_filters(df, trans_df)
    if len(df_f) == 0: return st.warning("No data")
    
    try:
        stats = get_user_statistics(df_f, prediction_col=get_pred_col(df_f), probability_col=get_prob_col(df_f))
    except:
        pred_col, prob_col = get_pred_col(df_f), get_prob_col(df_f)
        stats = {
            'total_users': len(df_f),
            'at_risk_users': df_f[pred_col].sum() if pred_col in df_f.columns else 0,
            'churn_rate': (df_f[pred_col].sum() / len(df_f) * 100) if pred_col in df_f.columns else 0,
            'avg_risk_score': (df_f[prob_col].mean() * 100) if prob_col in df_f.columns else 0
        }
    
    cols = st.columns(4)
    cols[0].metric("Total Users", f"{stats.get('total_users', 0):,}")
    cols[1].metric("At Risk", f"{stats.get('at_risk_users', 0):,}")
    cols[2].metric("Churn Rate", f"{stats.get('churn_rate', 0):.1f}%")
    cols[3].metric("Avg Risk", f"{stats.get('avg_risk_score', 0):.1f}%")
    
    chart_type = st.radio("Chart:", ["Churn Status", "Monthly Churn"], horizontal=True)
    
    if chart_type == "Churn Status" and trans_f is not None:
        fig = plot_current_churn_status_pie(df_f, trans_f)
        st.plotly_chart(fig, use_container_width=True)
    elif chart_type == "Monthly Churn" and trans_f is not None:
        fig = plot_monthly_churn_increase(trans_f)
        st.plotly_chart(fig, use_container_width=True)

def render_risk_analysis(df):
    st.header("🎯 Risk Analysis")
    df_f, _ = render_filters(df, None)
    if len(df_f) == 0: return st.warning("No data")
    
    view = st.radio("View:", ["Risk Distribution", "Segmentation", "Geographic"], horizontal=True)
    
    if view == "Risk Distribution":
        fig = plot_risk_distribution_bar(df_f, probability_col=get_prob_col(df_f))
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Segmentation":
        col1, col2 = st.columns(2)
        with col1:
            fig = plot_user_risk_analysis(df_f, prediction_col=get_pred_col(df_f), probability_col=get_prob_col(df_f))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = plot_churn_segmentation(df_f, prediction_col=get_pred_col(df_f), probability_col=get_prob_col(df_f))
            st.plotly_chart(fig, use_container_width=True)
    elif view == "Geographic":
        fig = plot_geographic_map(df_f, metric='risk', state_col='state', probability_col=get_prob_col(df_f))
        st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Top 20 At-Risk Users")
    prob_col = get_prob_col(df_f)
    top = df_f[['id_user', prob_col, 'state']].sort_values(prob_col, ascending=False).head(20)
    top[prob_col] = (top[prob_col] * 100).round(2).astype(str) + '%'
    st.dataframe(top, use_container_width=True)

def render_predictions(df):
    st.header("🔮 Predictions & Scenarios")
    trans_df = load_transaction_data("ReferenceFiles/combined_transactions (1).csv") if Path("ReferenceFiles/combined_transactions (1).csv").exists() else None
    
    view = st.radio("View:", ["Trend Predictions", "Strategy Scenarios"], horizontal=True)
    
    if view == "Trend Predictions" and trans_df is not None:
        fig = plot_churn_trend_with_predictions(df, trans_df, future_months=3)
        st.plotly_chart(fig, use_container_width=True)
    elif view == "Strategy Scenarios":
        fig = plot_churn_tendency_with_strategies(df)
        st.plotly_chart(fig, use_container_width=True)

def main():
    st.set_page_config(page_title="Churn Dashboard", page_icon="📊", layout="wide")
    
    st.sidebar.title("🎯 Churn Risk Dashboard")
    page = st.sidebar.radio("Navigate:", ["Overview & KPIs", "Risk Analysis", "Predictions"])
    
    uploaded = st.sidebar.file_uploader("Upload User Data", type=['csv'])
    
    try:
        if uploaded:
            result = predict_churn(uploaded, model_type='both')
        else:
            user_file = "ReferenceFiles/usuarios.csv"
            if not Path(user_file).exists(): return st.error("Upload user data or provide reference file")
            result = predict_churn(user_file, model_type='both')
        
        df = result[0] if isinstance(result, tuple) else result
        if df is None: return st.error("Failed to load data")
        st.sidebar.success(f"✅ {len(df):,} users loaded")
    except Exception as e:
        return st.error(f"Error loading data: {str(e)}")
    
    trans_df = load_transaction_data("ReferenceFiles/combined_transactions (1).csv") if Path("ReferenceFiles/combined_transactions (1).csv").exists() else None
    
    if page == "Overview & KPIs": render_overview(df, trans_df)
    elif page == "Risk Analysis": render_risk_analysis(df)
    elif page == "Predictions": render_predictions(df)

if __name__ == "__main__": main()