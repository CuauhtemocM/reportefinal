# Churn Risk Dashboard

A comprehensive Streamlit dashboard for churn risk prediction and analysis, featuring machine learning models (XGBoost and Neural Network) to predict user churn and provide actionable insights.

## Features

- **Three-Page Dashboard:**
  - **Page 1: Overview & KPIs** - Key metrics, monthly trends, and geographic distribution
  - **Page 2: Risk Analysis** - Detailed segmentation, churn cause analysis, and user insights
  - **Page 3: Predictions & Scenarios** - ML predictions with strategy scenario modeling

- **Machine Learning Models:**
  - XGBoost classifier for churn prediction
  - Neural Network model for alternative predictions
  - Feature transformation pipeline matching training data

- **Interactive Visualizations:**
  - Monthly trend charts (Churn Rate, Transactions, Avg Amount per User)
  - Geographic distribution maps (Mexican states)
  - Risk distribution charts
  - Churn cause analysis
  - Strategy impact simulations

- **Data Processing:**
  - Automatic preprocessing pipeline
  - Real-time calculations from transaction data
  - Filtering by state and date range
  - Pre-processed data caching for performance

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd finalproject
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Running the Dashboard

```bash
streamlit run dashboard6.py
```

The dashboard will automatically:
- Check for pre-processed data
- Run preprocessing if data is missing
- Load ML models and make predictions
- Display interactive visualizations

### Standalone Preprocessing

To preprocess data without running the dashboard:

```bash
python dashboard6.py --preprocess
```

This generates:
- `processed_data/monthly_churn.csv` - Monthly churn rates
- `processed_data/current_churn_status.csv` - Current churn status for all users
- `processed_data/monthly_metrics.csv` - Aggregated monthly metrics

## Project Structure

```
finalproject/
├── dashboard6.py              # Main dashboard application
├── src/
│   ├── data_loader.py         # Data loading and preprocessing
│   ├── inference.py           # ML model predictions
│   ├── plots.py               # Visualization functions
│   └── layout.py              # UI components and styling
├── modelos_entrenados/        # Trained ML models
│   ├── xgboost_model.pkl
│   ├── neural_network_model.pkl
│   └── power_transformer.pkl
├── ReferenceFiles/            # Input data files
│   ├── combined_transactions (1).csv
│   └── pase_integrada (3).csv
├── processed_data/            # Generated preprocessed data
│   ├── monthly_churn.csv
│   ├── current_churn_status.csv
│   └── monthly_metrics.csv
└── requirements.txt           # Python dependencies
```

## Required Files

### Data Files
- `ReferenceFiles/combined_transactions (1).csv` - Transaction data
- `ReferenceFiles/pase_integrada (3).csv` - User data

### Model Files
- `modelos_entrenados/xgboost_model.pkl` - XGBoost model
- `modelos_entrenados/neural_network_model.pkl` - Neural Network model
- `modelos_entrenados/power_transformer.pkl` - Data transformer

## Features by Page

### Page 1: Overview & KPIs
- **KPI Cards:** Total Users, Safe Users, At-Risk Users, Churn Status %
- **Monthly Trends:** Historical performance metrics with chart selector
- **Geographic Distribution:** Interactive map showing user concentration by Mexican state

### Page 2: Risk Analysis
- **Churn Trend with ML Prediction:** Historical churn rates with next month prediction
- **User Analysis:** Primary churn drivers for at-risk users
- **Churn Cause Analysis:** Breakdown of churn reasons with filters
- **Top At-Risk Users:** Table of users with highest churn probability

### Page 3: Predictions & Scenarios
- **Strategy Cards:** Interactive cards for different intervention strategies
- **Total Users Tendency:** Forecast of total users with strategy impact visualization
- **Strategy Impact:** Simulated effect of strategies on churn reduction

## Filtering

The dashboard supports filtering by:
- **State:** Filter users by Mexican state
- **Date Range:** Filter transactions by date range (month-based)

Filters are applied across all pages and visualizations.

## Technical Details

- **Framework:** Streamlit
- **Visualization Libraries:** Plotly, ECharts (via streamlit-echarts)
- **ML Libraries:** XGBoost, scikit-learn
- **Data Processing:** Pandas, NumPy
- **Churn Definition:** 42-day inactivity threshold

## Development

### Code Organization
- Modular architecture with separate modules for data loading, inference, plotting, and layout
- Preprocessing pipeline for performance optimization
- Caching of pre-processed data
- Error handling and fallback mechanisms

### Adding New Features
1. Data processing functions: `src/data_loader.py`
2. Visualization functions: `src/plots.py`
3. UI components: `src/layout.py`
4. ML predictions: `src/inference.py`

## License

[Specify your license here]

## Authors

Churn Risk Dashboard Team

## Acknowledgments

- Streamlit for the dashboard framework
- XGBoost and scikit-learn for ML capabilities
- Plotly and ECharts for visualizations

