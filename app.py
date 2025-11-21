#%%
import streamlit as st
import numpy as np
import joblib

#%%
model = joblib.load("best_model.pkl")

st.title("Preditor de notas de Exames")

study_hours = st.slider("Horas de Estudo por dia", 0.0,12.0,2.0)
attendance = st.slider("Porcentagem de Presença",0.0,100.0,80.0)
mental_health = st.slider("Grau de Sanidade Mental(1-10)",1,10,5)
sleep_hours = st.slider("Horas de sono por Noite",0.0,12.0,7.0)
part_time_job = st.selectbox("Estágio", ["Não","Sim"])

esg_encoded = 1 if part_time_job == "Sim" else 0

if st.button("Preveja A sua Nota"):
    
    input_data = np.array([[study_hours,attendance,mental_health, sleep_hours, esg_encoded]])
    pred = model.predict(input_data)[0]
    
    pred = max(0, min(100,pred))
    
    st.success(f"A sua nota é: {pred:.2f}")
    
