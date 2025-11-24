import streamlit as st

##### Input Widgets
## https://docs.streamlit.io/develop/api-reference/widgets

st.write("Botones")

st.write("Boton sencillo")
st.button("Click me")

st.write("")
st.write("Selección")

st.write("st_checkbox")
st.checkbox("Agree?")

st.write("st_toggle")
st.toggle("Incluir fines de semanas")

st.write("st_radio")
st.radio("¿De acuerdo?", ["Si","No"])

st.write("st_select multiple")
st.multiselect("Dias a revisar", [1,2,3,4,5,6])

st.write("slider")
st.select_slider("Dias a revisar", [1,2,3,4,5,6])


st.write("")
st.write("Selección de Fecha")
st.date_input("Tu cumpleaños")

st.write("")
st.write("Entrada de texto")

st.text_input("Escribe tu nombre")

st.write("Entrada de texto multilinea")
st.text_area("Escribe tu ensayo")
