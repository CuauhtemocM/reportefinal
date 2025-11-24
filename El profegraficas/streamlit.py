import streamlit as st
import plotly.express as px
import pandas as pd

df = px.data.gapminder()

continent_list = df["continent"].unique()

continent = st.selectbox(label = "Choose a continent", options= continent_list)

### Filtramos por continente
df_filtered = df[(df["continent"]==continent)]

### Creamos una gráfica de la esperanza de vida por país en el continente elegido
title = f"Esperanza de vida por país en "+continent
fig = px.line(df_filtered, x="year", y='lifeExp', color='country', title=title)

### Mostramos la figura
st.plotly_chart(fig, use_container_width=True)

### Version con streamlit plot
st.line_chart(df_filtered, x="year", y='lifeExp', color='country')