# PROJECT BLUEPRINT – CHURN RISK DASHBOARD

## 1. Goal

Build an interactive **Streamlit web app** that:

1. **Predicts churn / risk** for each client using: (The process to train is in C:\Users\temit\Desktop\finalproject\Previouswork\modelofinal.ipynb)
   - A trained **XGBoost model** (`xgboost_model.pkl`)
   - A trained **Neural Network model** (`neural_network_model.pkl`)
2. Shows a **dashboard** with:
   - Churn monthly average increase
   - Historical client & risk distribution
   - Monthly trends (users, churn, transactions, amounts)
   - Risk assessment by tier and motive for churn
   - App usage statistics
3. Allows loading new data files (CSV/Parquet) to:
   - Recalculate metrics
   - Generate updated plots
   - Run predictions on new users / clients

(Visual layout reference: Dashboard Improvement (3).pdf). :contentReference[oaicite:0]{index=0}


## 2. Tech Stack

- **Language:** Python 3
- **Web framework:** Streamlit
- **ML:** scikit-learn, XGBoost, (sklearn MLP or equivalent NN wrapped in sklearn-style API)
- **Data:** pandas, numpy
- **Serialization:** `pickle` or `joblib` for models and preprocessing
- **Visualization:** Streamlit charts (`st.line_chart`, `st.bar_chart`, `st.pyplot`, `plotly` if needed)

## 3. Repository Structure (target)

```text
.
├─ dashboard.py                    # Main Streamlit entrypoint
├─ blueprint.md              # This file
├─ modelos_entrenados/
│  ├─ xgboost_model.pkl
│  ├─ neural_network_model.pkl
├─ ReferenceFiles/
│  ├─ pase_integrada (3).csv       # Data agregated by user. It has 'creationflow', 'age', 'gender', 'occupation', 'qualification', 'state', 'stateofbirth', 'usertype', 'userchannel', 'id_user', 'last_transaction_date', 'second_last', 'gap_last_2', 'days_last_to_global_last', 'max_dias_inactividad', 'churn', 'first_transaction_date', 'antiguedad_cliente_days', 'antiguedad_categoria', 'total_trx', 'total_amount', 'trx_share_global', 'trx_share_global_avg', 'share_tier', 'total_trx_vs_avg_pct', 'llamadas_cc', 'minutos_cc', 'aht_promedio_cc', 'avg_days_between_trx', 'contact_incidents_total', 'contact_incidents_cancel_claim', dtype='object'
│  └─ combined_transactions (1).csv     # Historical labeled data 'fechaf', 'evento2', 'trnx', 'amount', 'id_user'
├─ src/
│  ├─ data_loader.py         # File upload, cleaning, feature engineering
│  ├─ features.py            # Feature transformation helpers (if not using sklearn Pipeline)
│  ├─ inference.py           # Load models, run predictions
│  ├─ metrics.py             # Aggregate KPIs for dashboard
│  ├─ plots.py               # Functions that return Streamlit/Matplotlib/Plotly figures
│  └─ layout.py              # Reusable layout sections (cards, headers, filters)
└─ requirements.txt


