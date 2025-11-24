import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os

# Configuración de la página
st.set_page_config(page_title="Dashboard - Tiroteos Policiales USA", layout="wide")

# Título principal con HTML personalizado
st.markdown("""
    <div style='background-color: #1f77b4; padding: 20px; border-radius: 10px;'>
        <h1 style='color: white; text-align: center;'>
            Dashboard de Análisis de Tiroteos Policiales en USA
        </h1>
        <p style='color: white; text-align: center; font-size: 18px;'>
            Análisis basado en datos de 2015 - A01067820 Cuauhtémoc Maldonado
        </p>
    </div>
""", unsafe_allow_html=True)

st.write("")

# Obtener la ruta base del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'ReferenceFiles', 'Policekillings')

# Cargar datos con cache para optimización
@st.cache_data
def load_data():
    mhhi_df = pd.read_csv(os.path.join(DATA_DIR, 'MedianHouseholdIncome2015.csv'), encoding='latin-1')
    ppbp_df = pd.read_csv(os.path.join(DATA_DIR, 'PercentagePeopleBelowPovertyLevel.csv'), encoding='latin-1')
    po25_df = pd.read_csv(os.path.join(DATA_DIR, 'PercentOver25CompletedHighSchool.csv'), encoding='latin-1')
    pkUS_df = pd.read_csv(os.path.join(DATA_DIR, 'PoliceKillingsUS4.csv'), encoding='latin-1')
    p2015_df = pd.read_csv(os.path.join(DATA_DIR, 'population2015.csv'), encoding='latin-1')
    race_df = pd.read_csv(os.path.join(DATA_DIR, 'Races.csv'), encoding='latin-1')
    srbc2_df = pd.read_csv(os.path.join(DATA_DIR, 'ShareRaceByCity2.csv'), encoding='latin-1')
    
    # Limpiar datos de ingreso
    mhhi_df['Median Income'] = pd.to_numeric(mhhi_df['Median Income'], errors='coerce')
    
    return mhhi_df, ppbp_df, po25_df, pkUS_df, p2015_df, race_df, srbc2_df

# Cargar datos
mhhi_df, ppbp_df, po25_df, pkUS_df, p2015_df, race_df, srbc2_df = load_data()

# ============ BARRA LATERAL CON WIDGETS DE ENTRADA ============
st.sidebar.header("Filtros Generales")

# Diccionario de razas
razas_dict = {
    'Todas': 'Todas las razas',
    'W': 'Blanco (W)',
    'B': 'Negro (B)',
    'H': 'Hispano (H)',
    'A': 'Asiático (A)',
    'N': 'Nativo Americano (N)',
    'O': 'Otro (O)'
}

# Widget 1: Filtro de raza general (afecta todas las visualizaciones)
filtro_raza_general = st.sidebar.selectbox(
    "Filtrar por raza (Todas las visualizaciones)",
    options=list(razas_dict.keys()),
    format_func=lambda x: razas_dict[x],
    index=0,
    help="Este filtro afecta TODAS las visualizaciones del dashboard"
)

# Widget 2: Selector de número de estados
num_estados = st.sidebar.slider(
    "Número de estados a mostrar",
    min_value=5,
    max_value=15,
    value=10,
    step=1,
    help="Número de estados en rankings"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Filtros Específicos Demográficos")

st.sidebar.markdown("""
<div style='background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin-bottom: 15px;'>
    <p style='font-size: 13px; margin: 0;'>
        Nota: Los siguientes filtros solo afectan las visualizaciones 5 y 6
    </p>
</div>
""", unsafe_allow_html=True)

# Widget 3: Filtro de rango de edad
edad_minima, edad_maxima = st.sidebar.slider(
    "Rango de edad de las víctimas",
    min_value=int(pkUS_df['age'].min()),
    max_value=int(pkUS_df['age'].max()),
    value=(25, 40),
    help="Filtra los análisis demográficos por rango de edad"
)

# Widget 4: Selector de raza específico para análisis demográfico
raza_seleccionada = st.sidebar.selectbox(
    "Raza para análisis demográfico",
    options=['W', 'B', 'H', 'A', 'N', 'O'],
    format_func=lambda x: razas_dict[x],
    index=0,
    help="Selecciona la raza para análisis demográfico detallado (visualizaciones 5 y 6)"
)

# Widget 5: Selector de género
genero_seleccionado = st.sidebar.radio(
    "Género para análisis demográfico",
    options=['M', 'F'],
    format_func=lambda x: 'Masculino' if x == 'M' else 'Femenino',
    index=0,
    help="M=Masculino, F=Femenino"
)

st.sidebar.markdown("---")
st.sidebar.info("Este dashboard presenta visualizaciones del análisis de tiroteos policiales en Estados Unidos durante 2015.")

# Aplicar filtro de raza general
if filtro_raza_general != 'Todas':
    pkUS_df_filtrado = pkUS_df[pkUS_df['race'] == filtro_raza_general].copy()
else:
    pkUS_df_filtrado = pkUS_df.copy()

# Métricas principales
st.markdown("### Métricas Principales del Dataset")

# Mostrar si hay filtro activo
if filtro_raza_general != 'Todas':
    st.markdown(f"""
        <div style='background-color: #d4edda; padding: 10px; border-radius: 5px; border-left: 5px solid #28a745; margin-bottom: 15px;'>
            <p style='color: #155724; font-size: 14px; margin: 0;'>
                <strong>Filtro activo:</strong> Mostrando solo datos de {razas_dict[filtro_raza_general]}
            </p>
        </div>
    """, unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total de Incidentes", len(pkUS_df_filtrado))
with col2:
    st.metric("Estados Afectados", pkUS_df_filtrado['state'].nunique())
with col3:
    st.metric("Ciudades Afectadas", pkUS_df_filtrado['city'].nunique())
with col4:
    edad_promedio = pkUS_df_filtrado['age'].mean()
    st.metric("Edad Promedio", f"{edad_promedio:.1f} años")

st.markdown("---")

# ============ TABS PARA ORGANIZAR LAS VISUALIZACIONES ============
tab1, tab2, tab3 = st.tabs(["Análisis Geográfico y Socioeconómico", "Análisis de Armas", "Análisis Demográfico"])

# TAB 1: ANÁLISIS GEOGRÁFICO Y SOCIOECONÓMICO
with tab1:
    st.header("Análisis Geográfico y Socioeconómico")
    
    # Visualización 1: Estados con más ciudades donde surgió un tiroteo
    st.subheader("1. Estados con más ciudades donde surgió un tiroteo policial")
    
    cities_per_state = pkUS_df_filtrado.groupby('state')['city'].nunique().sort_values(ascending=False)
    top_10 = cities_per_state.head(10)
    
    fig1, ax1 = plt.subplots(figsize=(12, 6))
    bars = ax1.bar(top_10.index, top_10.values, color='steelblue', edgecolor='navy', linewidth=1.5)
    ax1.set_title('Estados con más ciudades donde surgió un tiroteo policial', fontsize=16, fontweight='bold')
    ax1.set_xlabel('Estado', fontsize=13)
    ax1.set_ylabel('Número de ciudades', fontsize=13)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Agregar valores en las barras
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    st.pyplot(fig1)
    plt.close()
    
    st.markdown("""
        <div style='background-color: #e7f3ff; padding: 15px; border-radius: 10px; border-left: 5px solid #1f77b4; margin-top: 15px;'>
            <p style='color: #1565c0; font-size: 15px; margin: 0;'>
                <strong>Observación:</strong> California lidera con una gran diferencia, seguido por Texas y Florida. 
                Estos son también los estados más poblados del país.
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    st.write("")
    
    # Visualización 2: Niveles de ingreso en estados con mayor número de muertes (enfermedad mental)
    st.subheader("2. Niveles de ingreso en los estados con mayor número de muertes")
    st.markdown("*Análisis enfocado en víctimas con signos de enfermedad mental*")
    
    # Filtrar por enfermedad mental
    mental_illness = pkUS_df_filtrado[pkUS_df_filtrado['signs_of_mental_illness'] == True]
    
    # Contar muertes por estado
    deaths = mental_illness['state'].value_counts().head(10)
    
    # Calcular ingreso promedio por estado
    income = mhhi_df.groupby('Geographic Area')['Median Income'].mean()
    
    # Preparar datos para el heatmap
    labels = []
    colors = []
    for state in deaths.index:
        if state in income.index:
            labels.append(f'${income[state]:,.0f}')
            colors.append(deaths[state])
        else:
            labels.append('N/A')
            colors.append(deaths[state])
    
    # Crear heatmap
    fig2, ax2 = plt.subplots(figsize=(10, 8))
    
    # Crear matriz para el heatmap
    data_matrix = [[c] for c in colors]
    label_matrix = [[l] for l in labels]
    
    sns.heatmap(data_matrix, annot=label_matrix, fmt='', cmap='Reds', 
                yticklabels=deaths.index, xticklabels=['Ingreso Medio del Hogar'],
                cbar_kws={'label': 'Número de Muertes'}, ax=ax2,
                linewidths=2, linecolor='white')
    
    ax2.set_title('Niveles de Ingreso en Estados con Mayor Número de Muertes\n(Víctimas con signos de enfermedad mental)', 
                  fontsize=14, fontweight='bold', pad=20)
    
    st.pyplot(fig2)
    plt.close()
    
    st.markdown("""
        <div style='background-color: #fff3cd; padding: 15px; border-radius: 10px; border-left: 5px solid #ffc107; margin-top: 15px;'>
            <p style='color: #856404; font-size: 15px; margin: 0;'>
                <strong>Insight:</strong> El heatmap muestra la relación entre el ingreso medio del hogar y 
                el número de incidentes con víctimas que presentaban signos de enfermedad mental. 
                Los colores más intensos indican mayor número de muertes.
            </p>
        </div>
    """, unsafe_allow_html=True)

# TAB 2: ANÁLISIS DE ARMAS
with tab2:
    st.header("Análisis de Armas Utilizadas")
    
    # Visualización 3: Armas más comunes utilizadas
    st.subheader("3. Armas más comunes utilizadas por atacantes")
    
    armas = pkUS_df_filtrado['armed'].value_counts().head(10)
    
    fig3, ax3 = plt.subplots(figsize=(12, 7))
    
    # Crear gráfico de barras horizontales con colores degradados
    colors_armas = plt.cm.Reds(range(50, 250, 200//len(armas)))
    bars = ax3.barh(armas.index, armas.values, color=colors_armas, edgecolor='darkred', linewidth=1.5)
    
    ax3.set_title('Armas más comunes utilizadas por atacantes', fontsize=16, fontweight='bold')
    ax3.set_xlabel('Cantidad de incidentes', fontsize=13)
    ax3.set_ylabel('Tipo de arma', fontsize=13)
    ax3.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Agregar valores en las barras
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax3.text(width + 5, bar.get_y() + bar.get_height()/2.,
                f'{int(width)}', ha='left', va='center', fontsize=11, fontweight='bold')
    
    # Invertir el eje Y para que el más común esté arriba
    ax3.invert_yaxis()
    
    st.pyplot(fig3)
    plt.close()
    
    st.write("")
    st.write("")
    
    # Visualización 4: Estados con tiroteos con armas de juguete (mapa)
    st.subheader("4. Estados con tiroteos con armas de juguete")
    
    # Filtrar tiroteos con arma de juguete
    toy_weapon = pkUS_df_filtrado[pkUS_df_filtrado['armed'] == 'toy weapon']
    
    if len(toy_weapon) > 0:
        # Contar por estado
        estados_toy = toy_weapon['state'].value_counts().reset_index()
        estados_toy.columns = ['state', 'count']
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Crear mapa coroplético
            fig_toy = px.choropleth(estados_toy,
                                    locations='state',
                                    locationmode='USA-states',
                                    color='count',
                                    scope='usa',
                                    color_continuous_scale='Reds',
                                    labels={'count': 'Número de tiroteos'},
                                    title='Distribución Geográfica de Tiroteos con Armas de Juguete')
            
            fig_toy.update_layout(
                height=500,
                geo=dict(bgcolor='rgba(0,0,0,0)')
            )
            
            st.plotly_chart(fig_toy, use_container_width=True)
        
        with col2:
            st.markdown("### Estadísticas")
            st.metric("Total de incidentes", len(toy_weapon))
            st.metric("Estados afectados", toy_weapon['state'].nunique())
            
            st.markdown("### Top 5 Estados")
            top_toy = estados_toy.nlargest(5, 'count')
            for idx, row in top_toy.iterrows():
                st.markdown(f"**{row['state']}**: {row['count']} incidentes")
        
        st.markdown("""
            <div style='background-color: #f8d7da; padding: 15px; border-radius: 10px; border-left: 5px solid #dc3545; margin-top: 15px;'>
                <p style='color: #721c24; font-size: 15px; margin: 0;'>
                    <strong>Alerta:</strong> Estos casos son particularmente trágicos, ya que las víctimas 
                    portaban réplicas de armas. Esto subraya la importancia de la capacitación policial 
                    para evaluar situaciones de amenaza.
                </p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("No hay datos de armas de juguete disponibles")

# TAB 3: ANÁLISIS DEMOGRÁFICO
with tab3:
    st.header("Análisis Demográfico Detallado")
    
    st.markdown(f"""
        <div style='background-color: #e7f3ff; padding: 15px; border-radius: 10px; border-left: 5px solid #1f77b4;'>
            <h4 style='color: #0d47a1; margin-top: 0;'>Filtros Activos</h4>
            <p style='color: #1565c0; font-size: 15px; margin: 0;'>
                <strong>Rango de edad:</strong> {edad_minima} - {edad_maxima} años<br>
                <strong>Raza:</strong> {razas_dict[raza_seleccionada]}<br>
                <strong>Género:</strong> {'Masculino' if genero_seleccionado == 'M' else 'Femenino'}
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    st.write("")
    
    # Aplicar filtros para análisis demográfico
    filtro_demografico = pkUS_df_filtrado[
        (pkUS_df_filtrado['race'] == raza_seleccionada) & 
        (pkUS_df_filtrado['gender'] == genero_seleccionado) &
        (pkUS_df_filtrado['age'] >= edad_minima) & 
        (pkUS_df_filtrado['age'] <= edad_maxima)
    ]
    
    # Mostrar métricas del filtro
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Incidentes filtrados", len(filtro_demografico))
    with col2:
        st.metric("Estados afectados", filtro_demografico['state'].nunique())
    with col3:
        if len(filtro_demografico) > 0:
            st.metric("Edad promedio", f"{filtro_demografico['age'].mean():.1f} años")
        else:
            st.metric("Edad promedio", "N/A")
    
    st.write("")
    
    # Visualización 5: Análisis demográfico específico (gráfico de burbujas)
    st.subheader(f"5. Análisis: {razas_dict[raza_seleccionada]}, {'Hombre' if genero_seleccionado == 'M' else 'Mujer'}, {edad_minima}-{edad_maxima} años")
    
    if len(filtro_demografico) > 0:
        # Contar por estado
        datos_estado = filtro_demografico['state'].value_counts().head(num_estados).reset_index()
        datos_estado.columns = ['estado', 'cantidad']
        
        # Crear gráfico de burbujas
        fig_burbujas = px.scatter(
            datos_estado, 
            x='estado', 
            y='cantidad', 
            size='cantidad',
            color='cantidad', 
            color_continuous_scale='Reds',
            title=f'Top {num_estados} Estados - {razas_dict[raza_seleccionada]}, {"Masculino" if genero_seleccionado == "M" else "Femenino"}, {edad_minima}-{edad_maxima} años',
            labels={'cantidad': 'Número de incidentes', 'estado': 'Estado'},
            hover_data={'cantidad': True}
        )
        
        fig_burbujas.update_layout(
            height=500,
            showlegend=True,
            xaxis_title="Estado",
            yaxis_title="Número de incidentes"
        )
        
        fig_burbujas.update_traces(marker=dict(line=dict(width=2, color='DarkRed')))
        
        st.plotly_chart(fig_burbujas, use_container_width=True)
        
        # Tabla de datos
        st.markdown("### Datos Detallados")
        datos_estado_display = datos_estado.copy()
        datos_estado_display.columns = ['Estado', 'Cantidad de Incidentes']
        st.dataframe(datos_estado_display, use_container_width=True, hide_index=True)
        
    else:
        st.warning("No hay datos disponibles con los filtros seleccionados. Intenta ajustar los parámetros en la barra lateral.")
    
    st.write("")
    st.write("")
    
    # Visualización 6: Heatmap demográfico
    st.subheader(f"6. Heatmap: Estados con mayor concentración - {razas_dict[raza_seleccionada]}, {'Masculino' if genero_seleccionado == 'M' else 'Femenino'}, {edad_minima}-{edad_maxima} años")
    
    if len(filtro_demografico) > 0:
        # Contar por estado (top 10 para el heatmap)
        datos_heatmap = filtro_demografico['state'].value_counts().head(10)
        
        if len(datos_heatmap) > 0:
            # Crear heatmap
            fig6, ax6 = plt.subplots(figsize=(10, 8))
            
            # Preparar datos para el heatmap
            heatmap_data = [[val] for val in datos_heatmap.values]
            
            sns.heatmap(heatmap_data, 
                       annot=True, 
                       fmt='g', 
                       cmap='Reds',
                       yticklabels=datos_heatmap.index, 
                       xticklabels=['Número de Muertes'],
                       cbar_kws={'label': 'Intensidad'},
                       linewidths=2,
                       linecolor='white',
                       ax=ax6)
            
            ax6.set_title(f'Estados con Mayor Número de Muertes\n{razas_dict[raza_seleccionada]}, {"Masculino" if genero_seleccionado == "M" else "Femenino"}, {edad_minima}-{edad_maxima} años', 
                         fontsize=13, fontweight='bold', pad=20)
            
            st.pyplot(fig6)
            plt.close()
        else:
            st.info("No hay suficientes datos para generar el heatmap")
    else:
        st.warning("No hay datos disponibles con los filtros seleccionados.")

# ============ SECCIÓN DE CONCLUSIONES ============
st.markdown("---")
st.markdown("## Conclusiones del Análisis")

conclusion_col1, conclusion_col2 = st.columns(2)

with conclusion_col1:
    st.markdown("""
        <div style='background-color: #fff3cd; padding: 20px; border-radius: 10px; border-left: 5px solid #ffc107;'>
            <h4 style='color: #856404; margin-top: 0;'>¿California es el estado con mayor probabilidad de tiroteo?</h4>
            <p style='color: #856404; font-size: 16px;'><strong>No necesariamente.</strong> California tiene el mayor número absoluto de incidentes, 
            pero esto se debe principalmente a que es el estado más poblado. Al analizar los datos 
            ajustados por población (per cápita), otros estados pueden tener tasas más altas. 
            Es crucial considerar el tamaño poblacional para hacer comparaciones justas.</p>
        </div>
    """, unsafe_allow_html=True)

with conclusion_col2:
    st.markdown("""
        <div style='background-color: #d1ecf1; padding: 20px; border-radius: 10px; border-left: 5px solid #17a2b8;'>
            <h4 style='color: #0c5460; margin-top: 0;'>¿Existe un sesgo racial evidente?</h4>
            <p style='color: #0c5460; font-size: 16px;'>Los datos muestran que la mayoría de las víctimas son hombres blancos en números absolutos. 
            Sin embargo, esto no descarta la existencia de sesgos, ya que sería necesario un análisis 
            más profundo que considere las proporciones demográficas de cada grupo racial en la población 
            general. El factor que más destaca es el género, con una abrumadora mayoría de víctimas masculinas.</p>
        </div>
    """, unsafe_allow_html=True)

# Footer con información
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: gray; padding: 20px;'>
        <p>Dashboard creado con Streamlit | Datos de tiroteos policiales USA 2015</p>
        <p>A01067820 - Cuauhtémoc Maldonado</p>
    </div>
""", unsafe_allow_html=True)
