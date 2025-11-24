import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(page_title="AirBnB Price Predictor", page_icon="🏠", layout="wide")

# Title
st.title("🏠 AirBnB Price Prediction - Linear Regression")
st.markdown("---")

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("../ReferenceFiles/eirbnb.csv")
    return df

# Prepare data
@st.cache_data
def prepare_data(df):
    df_model = df.copy()
    
    features_to_use = ['property_type', 'room_type', 'accommodates', 'bathrooms', 
                       'bedrooms', 'beds', 'city', 'cancellation_policy', 
                       'cleaning_fee', 'number_of_reviews', 'review_scores_rating',
                       'host_has_profile_pic', 'host_identity_verified', 'instant_bookable']
    
    X = df_model[features_to_use].copy()
    y = df_model['log_price'].copy()
    
    # Handle missing values
    X['bathrooms'] = X['bathrooms'].fillna(X['bathrooms'].median())
    X['bedrooms'] = X['bedrooms'].fillna(X['bedrooms'].median())
    X['beds'] = X['beds'].fillna(X['beds'].median())
    X['review_scores_rating'] = X['review_scores_rating'].fillna(X['review_scores_rating'].median())
    
    # Convert boolean-like columns to numeric
    X['cleaning_fee'] = X['cleaning_fee'].map({True: 1, False: 0})
    X['host_has_profile_pic'] = X['host_has_profile_pic'].map({'t': 1, 'f': 0})
    X['host_identity_verified'] = X['host_identity_verified'].map({'t': 1, 'f': 0})
    X['instant_bookable'] = X['instant_bookable'].map({'t': 1, 'f': 0})
    
    # Fill any remaining NaN
    X = X.fillna(0)
    
    # Encode categorical variables
    categorical_cols = ['property_type', 'room_type', 'city', 'cancellation_policy']
    label_encoders = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    return X, y, label_encoders

# Train model
@st.cache_resource
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Linear Regression
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    
    return model, r2, X_test, y_test, y_pred

# Load and prepare data
with st.spinner("Loading data..."):
    df = load_data()
    X, y, label_encoders = prepare_data(df)

# Train model
st.header("🤖 Model Training")

with st.spinner("Training Linear Regression model..."):
    model, r2, X_test, y_test, y_pred = train_model(X, y)

st.success("✅ Model trained successfully!")

# Display R² Score
st.subheader("📊 Model Performance")
st.metric("R² Score", f"{r2:.4f}", help="R² measures how well the model explains the variance in the data")

st.markdown("---")

# Visualization
st.header("📈 Actual vs Predicted Prices")

fig = px.scatter(
    x=y_test, y=y_pred,
    labels={'x': 'Actual Log Price', 'y': 'Predicted Log Price'},
    title=f'Linear Regression: Actual vs Predicted (R² = {r2:.4f})',
    opacity=0.6
)
# Add perfect prediction line
fig.add_trace(go.Scatter(
    x=[y_test.min(), y_test.max()],
    y=[y_test.min(), y_test.max()],
    mode='lines',
    name='Perfect Prediction',
    line=dict(color='red', dash='dash', width=2)
))
fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.caption("🏠 AirBnB Price Prediction Model | Built with Streamlit")

