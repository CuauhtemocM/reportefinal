# ⚡ Quick Start Guide - Churn Prediction Dashboard

## 🚀 Launch Dashboard (3 Steps)

### Step 1: Open Terminal
Open PowerShell or Command Prompt in your project folder:
```bash
cd C:\Users\temit\Desktop\finalproject
```

### Step 2: Activate Virtual Environment
```bash
.\venv\Scripts\activate
```

You should see `(venv)` appear in your terminal prompt.

### Step 3: Run Dashboard
```bash
streamlit run dashboard.py
```

**That's it!** Your browser will automatically open to `http://localhost:8501`

---

## 🌐 Using the Dashboard

### Navigation (Sidebar)
The dashboard has **3 pages** accessible from the sidebar:

1. **📊 Business Overview**
   - Total users and at-risk users
   - Monthly churn rate trends
   - Transaction growth metrics
   - Average spend per user

2. **🎯 Risk Analysis**
   - Risk distribution (Low/Medium/High)
   - User segmentation by tier
   - Geographic analysis by state
   - Detailed risk breakdowns

3. **🔮 Predictive Analytics**
   - Future churn predictions (3-6 months)
   - Scenario analysis (what-if strategies)
   - User risk analysis by features
   - Multi-dimensional segmentation

### Settings (Sidebar)
- **Model Selection**: Choose between XGBoost or Neural Network
- **File Upload**: Upload your own user/transaction data (optional)
- **Filters**: Coming soon - filter by date ranges, tiers, etc.

---

## 📁 Default Data

The dashboard loads default data automatically:
- **Users**: `ReferenceFiles/pase_integrada (3).csv` (872,249 users)
- **Transactions**: `ReferenceFiles/combined_transactions (1).csv`
- **Model**: XGBoost (default)

---

## 🎯 Key Metrics Explained

### Churn Prediction (0 or 1)
- **0**: User is predicted to stay (safe)
- **1**: User is predicted to churn (at risk)

### Churn Probability (0.0 - 1.0)
- **0.0 - 0.3**: Low risk (green)
- **0.3 - 0.6**: Medium risk (yellow)
- **0.6 - 1.0**: High risk (red)

### Risk Tiers
- **Low Risk**: <30% probability of churning
- **Medium Risk**: 30-60% probability of churning
- **High Risk**: >60% probability of churning

---

## ⚙️ Advanced Options

### Run on Different Port
```bash
streamlit run dashboard.py --server.port 8502
```

### Run Without Auto-Opening Browser
```bash
streamlit run dashboard.py --server.headless true
```

### Stop the Dashboard
Press `Ctrl + C` in the terminal

---

## 📊 Upload Your Own Data

### User Data Format (CSV/Parquet)
Required columns:
- `total_amount`, `total_trx`, `llamadas_cc`, `aht_promedio_cc` (numerical)
- `share_tier`, `antiguedad_categoria`, `usertype`, `gender`, `occupation`, `creationflow` (categorical)

Optional columns:
- `id_user`, `churn`, `state`, etc.

### Transaction Data Format (CSV/Parquet)
Expected columns:
- `transaction_date`, `amount`, `user_id`, etc.

### How to Upload
1. Go to the sidebar
2. Look for "Upload User Data" section
3. Click "Browse files"
4. Select your CSV or Parquet file
5. Dashboard will automatically process and predict

---

## ❓ Troubleshooting

### Dashboard won't start
```bash
# Check if virtual environment is activated
# You should see (venv) in your prompt

# If not, activate it:
.\venv\Scripts\activate
```

### Package missing error
```bash
# Reinstall dependencies
pip install -r requirements.txt
```

### Port already in use
```bash
# Use a different port
streamlit run dashboard.py --server.port 8502
```

### Browser doesn't open
Manually navigate to: `http://localhost:8501`

---

## 🔍 What's Under the Hood

### Data Processing
1. Load user data (CSV/Parquet)
2. Validate and clean data
3. Select required features (10 total)
4. Handle missing values intelligently
5. Encode categorical variables (one-hot)
6. Transform numerical features (power transform)
7. **Align features with model expectations** ← NEW FIX!

### Prediction Flow
1. Load pre-trained models (XGBoost/Neural Network)
2. Extract expected features from model
3. Prepare data with feature alignment
4. Run predictions (binary: 0/1)
5. Calculate probabilities (continuous: 0.0-1.0)
6. Classify risk tiers (Low/Medium/High)
7. Display in dashboard

### Visualizations
- Built with ECharts (via streamlit-echarts)
- Interactive hover tooltips
- Responsive design
- Professional color scheme
- No emojis (as requested)

---

## 📚 File Structure

```
finalproject/
├── dashboard.py              ← Main entry point
├── requirements.txt          ← Dependencies
├── src/
│   ├── data_loader.py       ← Data processing
│   ├── inference.py         ← ML predictions
│   ├── plots.py             ← Visualizations
│   └── layout.py            ← UI components
├── modelos_entrenados/
│   ├── xgboost_model.pkl    ← XGBoost model
│   ├── neural_network_model.pkl
│   └── power_transformer.pkl
└── ReferenceFiles/
    ├── pase_integrada (3).csv
    └── combined_transactions (1).csv
```

---

## 💡 Tips for Best Experience

1. **Use Chrome/Edge**: Best browser compatibility with Streamlit
2. **Full Screen**: Press F11 for immersive view
3. **Refresh Data**: Click "Rerun" button (top-right) if data changes
4. **Model Comparison**: Try both XGBoost and Neural Network models
5. **Explore Pages**: Check all 3 pages for complete insights

---

## 🎓 Understanding the Models

### XGBoost Model
- **Type**: Gradient Boosting Classifier
- **Churn Rate**: ~29%
- **Strengths**: Fast, handles complex patterns
- **Best For**: Quick predictions, large datasets

### Neural Network Model
- **Type**: Multi-Layer Perceptron (MLP)
- **Churn Rate**: ~26%
- **Strengths**: Captures non-linear relationships
- **Best For**: Complex user behavior patterns

---

## 📞 Support

If you encounter any issues:
1. Check `VERIFICATION_REPORT.md` for detailed diagnostics
2. Verify all files are present
3. Ensure virtual environment is activated
4. Check Python version (should be 3.9+)

---

## 🎉 You're All Set!

Your churn prediction dashboard is ready to use. Explore the three pages, try different models, and gain insights into user behavior!

**Happy Analyzing! 📊**

