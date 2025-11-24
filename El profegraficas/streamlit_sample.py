import streamlit as st
import plotly.express as px

df = px.data.tips()

days=df.day.unique()

# Using object notation
add_selectbox = st.sidebar.selectbox(
    "Que dia quieres?",
    days
)

df_temp=df[df["day"]==add_selectbox]

st.table(data=df_temp.head(10))