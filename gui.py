import streamlit as st
import requests
import pandas as pd
import folium
from streamlit_folium import st_folium
import os

# --- Configuration ---
st.set_page_config(layout="wide")
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")

st.sidebar.title("Управление")

# --- Upload test dataset ---
u_x = st.sidebar.file_uploader("Загрузить X_test", type="csv")
if u_x and st.sidebar.button("Отправить файл"):
    requests.post(f"{BASE_URL}/api/v1/upload-test", files={"x_file": u_x.getvalue()})
    st.sidebar.success("X_test загружен")

# --- Upload additional dataset ---
u_extra = st.sidebar.file_uploader("Загрузить доп. датасет", type="csv")
if u_extra and st.sidebar.button("Отправить доп. файл"):
    requests.post(f"{BASE_URL}/api/v1/upload-extra", files={"extra_file": u_extra.getvalue()})
    st.sidebar.success("Дополнительный датасет загружен")

# --- Mode selection ---
mode = st.sidebar.selectbox("Режим", ["Историческое", "Прогнозное"])
level = st.sidebar.radio("Период", ["Час", "День", "Месяц"])

# --- Date and time selection ---
t_date = st.sidebar.date_input(
    "Дата", 
    value=pd.to_datetime("2023-01-01"),
    min_value=pd.to_datetime("1995-01-01"),
    max_value=pd.to_datetime("2026-01-01")
)
t_hour = st.sidebar.slider("Час", 0, 23, 12)

# --- Map display options ---
show_borders_only = st.sidebar.checkbox("Показать только границы (без данных)")

# --- Main update trigger ---
if st.sidebar.button("🗺 Обновить карту"):
    
    # Load geo data
    geo_json = requests.get(f"{BASE_URL}/api/v1/geojson").json()
    
    # Normalize region names for consistent matching
    for feature in geo_json['features']:
        name = feature['properties'].get('r_reg_name', '')
        feature['properties']['clean_name'] = (
            str(name).strip().upper().replace("Ё", "Е").replace("-", " ")
        )
    
    # Initialize map
    m = folium.Map(location=[45.3, 39.5], zoom_start=7, tiles="cartodbpositron")
    
    if show_borders_only:
        # Display only region borders
        folium.GeoJson(
            geo_json,
            style_function=lambda x: {
                'fillColor': 'transparent',
                'color': 'black',
                'weight': 1.5
            }
        ).add_to(m)
        
        st.info("Отображена карта с границами районов.")
        st_folium(m, width=1100, height=600, returned_objects=[])
        
    else:
        # Request data from API
        p = {"mode": mode, "level": level, "date": t_date.strftime('%Y-%m-%d'), "hour": t_hour}
        resp = requests.get(f"{BASE_URL}/api/v1/get-map-data", params=p)
        
        if resp.status_code == 200:
            val_map = resp.json()

            st.write(val_map)
            
            # Render choropleth map
            folium.Choropleth(
                geo_data=geo_json,
                data=pd.DataFrame(list(val_map.items()), columns=['muni', 'val']),
                columns=['muni', 'val'],
                key_on="feature.properties.r_reg_name",
                fill_color="YlOrRd",
                fill_opacity=0.7,
                line_opacity=0.2,
                legend_name="Потребление",
                nan_fill_color="white"
            ).add_to(m)
            
            st_folium(m, width=1100, height=600, returned_objects=[])
        else:
            st.error("Ошибка API. Убедитесь, что данные за эту дату существуют.")