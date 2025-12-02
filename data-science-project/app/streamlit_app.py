import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.title("Data Science Projekt - Modell Visualisierung")

# Modell & Scaler laden
model = joblib.load("../models/model.pkl")
scaler = joblib.load("../models/scaler.pkl")

st.header("Daten hochladen")
uploadet = st.file_uploader("CSV Datei auswählen", type=["csv"])

if uploadet:
    df = pd.read_csv(uploadet)
    st.write("Vorschau der Daten:", df.head())

    # EDA: Korrelationsmatrix (nur numerische Spalten)
    st.subheader("Korrelationsmatrix (numerische Spalten)")
    numeric_df = df.select_dtypes(include=["number"])
    fig, ax = plt.subplots()
    sns.heatmap(numeric_df.corr(), annot=False, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    # Vorhersage
    if st.button("Vorhersagen berechnen"):
        # X definieren (immer)
        if "target" in df.columns:
            X = df.drop(columns=["target"])
        else:
            X = df.copy()

        # Falls es nicht-numerische Spalten gibt: warnen / entfernen
        X_numeric = X.select_dtypes(include=["number"])
        if X_numeric.shape[1] != X.shape[1]:
            st.warning("Einige Spalten sind nicht-numerisch und werden vor Skalierung entfernt. "
                       "Stelle sicher, dass dein Modell mit diesen Features trainiert wurde oder bereite die Daten entsprechend vor.")
            X = X_numeric
        else:
            X = X_numeric

        # Versuchen zu skalieren und vorhersagen, mit hilfreichen Fehlermeldungen
        try:
            X_scaled = scaler.transform(X)
        except Exception as e:
            st.error(f"Fehler beim Skalieren der Daten: {e}")
            st.stop()

        try:
            preds = model.predict(X_scaled)
        except Exception as e:
            st.error(f"Fehler bei der Vorhersage: {e}")
            st.stop()

        # Vorhersagen an das Original-DataFrame anhängen (Align by index)
        df = df.copy()
        df["prediction"] = preds
        st.write("Daten mit Vorhersagen:", df)
