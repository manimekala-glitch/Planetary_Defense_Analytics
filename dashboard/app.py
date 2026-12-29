import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------
# PROJECT CONFIGURATION
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "asteroid_clean_v2.csv"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Planetary Defense Analytics",
    page_icon="🌌",
    layout="wide"
)

# --------------------------------
# LOAD DATA
# --------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, low_memory=False)

@st.cache_resource
def load_models():
    return {
        "classification": joblib.load(
            MODEL_DIR / "best_classification_model.pkl"
        ),
        "regression": joblib.load(
            MODEL_DIR / "best_regression_model.pkl"
        ),
        "clustering": joblib.load(
            MODEL_DIR / "clustering_model.pkl"
        ),
        "scaler": joblib.load(
            MODEL_DIR / "clustering_scaler.pkl"
        )
    }

# --------------------------------
# DATA PREPARATION
# --------------------------------

try:
    df = load_data()
    models = load_models()

except Exception as error:
    st.error(f"Project loading error: {error}")
    st.stop()
# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("🌌 Navigation")

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "Home",
        "Dataset Analysis",
        "Classification",
        "Regression",
        "Clustering",
        "Asteroid Prediction"
    ]
)

# --------------------------------
# HOME
# --------------------------------

if page == "Home":

    st.title("🌌 Planetary Defense Analytics")
    st.subheader("Asteroid Classification, Prediction and Clustering")

    st.markdown(
        "An end-to-end Machine Learning project "
        "for asteroid analysis and planetary defense."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Asteroids", f"{len(df):,}")
    col2.metric("Total Features", len(df.columns))
    col3.metric("Saved ML Models", "4")

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    1. Dataset Collection and Verification
    2. Exploratory Data Analysis
    3. Data Cleaning and Preprocessing
    4. Asteroid Classification
    5. Asteroid Diameter Regression
    6. K-Means Clustering
    7. Model Explainability using 
    8. Interactive Streamlit Dashboard
    """)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# --------------------------------
# DATASET ANALYSIS
# --------------------------------

elif page == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    col1, col2 = st.columns(2)

    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", df.shape[1])

    st.subheader("Dataset Information")
    st.dataframe(
        pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values
        }),
        use_container_width=True
    )

    st.subheader("Missing Values")

    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) > 0:
        st.bar_chart(missing)
    else:
        st.success("No missing values found.")

    st.subheader("Duplicate Records")
    st.write("Duplicate rows:", df.duplicated().sum())

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) > 0:
        st.subheader("Correlation Heatmap")

        corr = numeric_df.corr()

        fig = px.imshow(
            corr,
            title="Asteroid Feature Correlation",
            aspect="auto"
        )

        st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# CLASSIFICATION
# --------------------------------

elif page == "Classification":

    st.title("🎯 Asteroid Classification")

    model = models["classification"]

    st.write("Model:", type(model).__name__)

    st.subheader("Classification Model Details")

    st.write("Number of model features:",
             len(model.feature_names_in_))

    st.write("Classification model prediction")

    sample_index = st.number_input(
        "Select Dataset Row",
        min_value=0,
        max_value=len(df) - 1,
        value=0
    )

    if st.button("Run Classification"):

        features = list(model.feature_names_in_)

        st.write("PHA in model features:", 
                 any(c.lower().startswith("pha") for c in features))

        X = df.iloc[[int(sample_index)]].copy()

        X = pd.get_dummies(X)

        X = X.reindex(columns=features, fill_value=0)

        X = X.apply(pd.to_numeric, errors="coerce")

        X = X.fillna(0)

        prediction = model.predict(X)

        st.success(f"Predicted Asteroid Class: {prediction[0]}")

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(X)[0]

            result = pd.DataFrame({
                "Class": model.classes_,
                "Probability": probability
            })

            st.dataframe(result, use_container_width=True)

            fig = px.bar(
                result,
                x="Class",
                y="Probability",
                title="Classification Probability"
            )

            st.plotly_chart(fig, use_container_width=True)

            # SHAP EXPLAINABILITY

        st.subheader("SHAP Explainability")

        try:
            # Create SHAP Explainer
            explainer = shap.TreeExplainer(model)

            # Calculate SHAP values
            shap_values = explainer.shap_values(X)

            # Get predicted class index
            class_idx = list(model.classes_).index(prediction[0])

            # Handle different SHAP output formats
            if isinstance(shap_values, list):
                values = shap_values[class_idx][0]
                base = explainer.expected_value[class_idx]

            else:
                sv = np.asarray(shap_values)

                if sv.ndim == 3:
                    values = sv[0, :, class_idx]
                else:
                    values = sv[0]

                ev = np.asarray(explainer.expected_value)
                base = ev[class_idx] if ev.ndim else ev.item()

            # Create SHAP Explanation
            explanation = shap.Explanation(
                values=np.asarray(values).reshape(-1),
                base_values=float(np.asarray(base).reshape(-1)[0]),
                data=X.iloc[0].to_numpy(),
                feature_names=list(X.columns)
            )

            # Waterfall Plot
            fig_shap, ax = plt.subplots(figsize=(10, 6))

            shap.plots.waterfall(
                explanation,
                show=False
            )

            st.pyplot(fig_shap)

            plt.close(fig_shap)

        except Exception as e:
            st.warning(f"SHAP Error: {e}")

# --------------------------------
# REGRESSION
# --------------------------------

elif page == "Regression":

    st.title("📈 Asteroid Diameter Regression")

    model = models["regression"]

    st.write("Model:", type(model).__name__)

    st.write(
        "Number of model features:",
        len(model.feature_names_in_)
    )

    sample_index = st.number_input(
        "Select Asteroid Row",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        key="regression_row"
    )

    if st.button("Predict Diameter"):

        features = list(model.feature_names_in_)

        X = df.iloc[[int(sample_index)]][features].copy()

        X = X.apply(pd.to_numeric, errors="coerce")
        X = X.fillna(0)

        prediction = model.predict(X)

        st.success(
            f"Predicted Diameter: {prediction[0]:.4f}"
        )

        if "diameter" in df.columns:
            actual = df.iloc[int(sample_index)]["diameter"]

            st.info(f"Actual Diameter: {actual}")

# SHAP Explainability
        st.subheader("SHAP Explainability")

        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)

            if isinstance(shap_values, list):
                values = np.asarray(shap_values[0])[0]
            else:
                sv = np.asarray(shap_values)
                if sv.ndim == 3:
                    values = sv[0, :, 0]
                else:
                    values = sv[0]

            base = np.asarray(
                explainer.expected_value
            ).reshape(-1)[0]

            explanation = shap.Explanation(
                values=np.asarray(values).reshape(-1),
                base_values=float(base),
                data=X.iloc[0].to_numpy(),
                feature_names=list(X.columns)
            )

            fig_shap, ax = plt.subplots()
            shap.plots.waterfall(
                explanation,
                show=False
            )
            st.pyplot(fig_shap)
            plt.close(fig_shap)

        except Exception as e:
            st.warning(f"SHAP Error: {e}")

# ==============================
# CLUSTERING
# ==============================

elif page == "Clustering":

    st.title("🔵 Asteroid Clustering")

    cluster_model = models["clustering"]
    scaler = models["scaler"]

    st.write("Algorithm: K-Means")
    st.write("Number of features:", scaler.n_features_in_)

    sample_index = st.number_input(
        "Select Asteroid Row",
        min_value=0,
        max_value=len(df) - 1,
        value=0,
        key="cluster_row"
    )

    if st.button("Run Clustering"):

        try:
            X_row = df.iloc[[int(sample_index)]].copy()

            for col in ["om", "w", "ma"]:

                if col not in X_row.columns:
                    raise ValueError(f"Missing column: {col}")

                angle = np.deg2rad(
                    pd.to_numeric(
                        X_row[col], errors="coerce"
                    )
                )

                X_row[f"{col}_sin"] = np.sin(angle)
                X_row[f"{col}_cos"] = np.cos(angle)

            cluster_features = list(
                scaler.feature_names_in_
            )

            X_row = X_row.reindex(
                columns=cluster_features,
                fill_value=0
            )

            X_row = X_row.apply(
                pd.to_numeric,
                errors="coerce"
            ).fillna(0)

            X_scaled = scaler.transform(X_row)

            cluster_pred = cluster_model.predict(X_scaled)

            st.success(
                f"Asteroid Cluster: {cluster_pred[0]}"
            )

        except Exception as error:
            st.error(f"Clustering Error: {error}")

    # CLUSTER VISUALIZATION

    st.subheader("Cluster Visualization")

    try:
        # Use a sample for faster visualization
        plot_df = df.sample(
            n=min(5000, len(df)),
            random_state=42
        ).copy()

        X_plot = plot_df.copy()

        for col in ["om", "w", "ma"]:

            angle = np.deg2rad(
                pd.to_numeric(
                    X_plot[col], errors="coerce"
                )
            )

            X_plot[f"{col}_sin"] = np.sin(angle)
            X_plot[f"{col}_cos"] = np.cos(angle)

        cluster_features = list(
            scaler.feature_names_in_
        )

        X_plot = X_plot.reindex(
            columns=cluster_features,
            fill_value=0
        )

        X_plot = X_plot.apply(
            pd.to_numeric,
            errors="coerce"
        ).fillna(0)

        X_plot_scaled = scaler.transform(X_plot)

        plot_df["Cluster"] = cluster_model.predict(
            X_plot_scaled
        ).astype(str)

        fig = px.scatter(
            plot_df,
            x="H",
            y="albedo",
            color="Cluster",
            hover_name="full_name",
            title="Asteroid Cluster Distribution",
            labels={
                "H": "Absolute Magnitude",
                "albedo": "Albedo",
                "Cluster": "Cluster Group"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    except Exception as error:
        st.error(f"Cluster Visualization Error: {error}")
# --------------------------------
# ASTEROID PREDICTION
# --------------------------------

elif page == "Asteroid Prediction":

    st.title("🚀 Asteroid Prediction")

    st.write(
        "Select an asteroid record to run all "
        "saved machine learning models."
    )

    sample_index = st.number_input(
        "Select Asteroid Dataset Row",
        min_value=0,
        max_value=len(df) - 1,
        value=0
    )

    if st.button("Analyze Asteroid"):

        st.subheader("Selected Asteroid Details")

        X_raw = df.iloc[[int(sample_index)]].copy()

        st.dataframe(
            X_raw,
            use_container_width=True
        )

        # CLASSIFICATION
        st.subheader("☄️ Hazard Classification")

        try:
            clf = models["classification"]

            X_clf = pd.get_dummies(X_raw)

            X_clf = X_clf.reindex(
                columns=clf.feature_names_in_,
                fill_value=0
            )

            X_clf = X_clf.apply(
                pd.to_numeric,
                errors="coerce"
            ).fillna(0)

            pred = clf.predict(X_clf)

            st.success(
                f"Predicted Asteroid Class: {pred[0]}"
            )

            if hasattr(clf, "predict_proba"):
                prob = clf.predict_proba(X_clf)[0]

                st.write("Classification Probabilities")

                st.dataframe(
                    pd.DataFrame({
                        "Class": clf.classes_,
                        "Probability": prob
                    }),
                    use_container_width=True
                )

        except Exception as error:
            st.error(f"Classification Error: {error}")

        # REGRESSION
        st.subheader("📈 Diameter Prediction")

        try:
            reg = models["regression"]

            reg_features = list(reg.feature_names_in_)

            X_reg = X_raw.reindex(
                columns=reg_features,
                fill_value=0
            )

            X_reg = X_reg.apply(
                pd.to_numeric,
                errors="coerce"
            ).fillna(0)

            diameter_pred = reg.predict(X_reg)

            st.success(
                f"Predicted Diameter: {diameter_pred[0]:.4f}"
            )

            if "diameter" in df.columns:
                actual = X_raw["diameter"].iloc[0]

                st.info(
                    f"Actual Diameter: {actual}"
                )

        except Exception as error:
            st.error(f"Regression Error: {error}")

        # CLUSTERING
        st.subheader("🔵 Asteroid Clustering")

        try:
            cluster_model = models["clustering"]
            scaler = models["scaler"]

            cluster_features = list(
                scaler.feature_names_in_
            )

            X_cluster = X_raw.copy()

            for col in ["om", "w", "ma"]:

                if col in X_cluster.columns:

                    angle = np.deg2rad(
                        pd.to_numeric(
                            X_cluster[col],
                            errors="coerce"
                        )
                    )

                    X_cluster[f"{col}_sin"] = np.sin(angle)
                    X_cluster[f"{col}_cos"] = np.cos(angle)

            X_cluster = X_cluster.reindex(
                columns=cluster_features,
                fill_value=0
            )

            X_cluster = X_cluster.apply(
                pd.to_numeric,
                errors="coerce"
            ).fillna(0)

            X_scaled = scaler.transform(X_cluster)

            cluster_pred = cluster_model.predict(
                X_scaled
            )

            st.success(
                f"Asteroid Cluster: {cluster_pred[0]}"
            )

        except Exception as error:
            st.error(f"Clustering Error: {error}")