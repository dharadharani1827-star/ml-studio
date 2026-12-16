import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from ml_utils import (
    clean_data,
    detect_task_type,
    encode_single_input,
    prepare_features,
    train_classification_models,
    train_regression_models,
)

st.set_page_config(page_title="ML Studio", page_icon="📈", layout="wide")
st.title("📈 ML Studio: Auto-EDA & Model Benchmarker")
st.caption("Upload any CSV (or pick a sample dataset) to clean data, explore charts, compare ML models, and make live predictions.")


# --- Sidebar: Dataset Selection ---
st.sidebar.header("1. Load Dataset")
data_dir = Path("data")
sample_files = sorted(data_dir.glob("*.csv")) if data_dir.exists() else []

source_options = ["Upload CSV"]
if sample_files:
    source_options.insert(0, "Use Sample Dataset")

data_source = st.sidebar.radio("Choose data source:", source_options)

raw_df = None
dataset_name = None

if data_source == "Use Sample Dataset" and sample_files:
    chosen_file = st.sidebar.selectbox(
        "Select sample CSV:",
        sample_files,
        format_func=lambda p: p.name,
    )
    raw_df = pd.read_csv(chosen_file)
    dataset_name = chosen_file.name
else:
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file:", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        dataset_name = uploaded_file.name
    elif not sample_files:
        st.sidebar.info("Tip: Create a 'data/' folder and put your sample CSVs inside it for quick demos.")

if raw_df is None:
    st.info("👈 Upload a CSV file or select a sample dataset from the sidebar to get started.")
    st.stop()

# Reset trained models if the user switches to a different dataset
if st.session_state.get("dataset_name") != dataset_name:
    st.session_state["dataset_name"] = dataset_name
    st.session_state.pop("training_state", None)

# --- Tabs ---
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Data & Cleaning",
    "2️⃣ Visual EDA",
    "3️⃣ Train & Compare",
    "4️⃣ Live Predict",
])


# ==========================================
# TAB 1: DATA INSPECTION & CLEANING
# ==========================================
with tab1:
    st.subheader(f"Dataset: `{dataset_name}`")

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Raw Rows", raw_df.shape[0])
    col_b.metric("Raw Columns", raw_df.shape[1])
    col_c.metric("Total Missing Cells", int(raw_df.isnull().sum().sum()))

    with st.expander("View column types & missing value counts"):
        summary_df = pd.DataFrame({
            "Data Type": raw_df.dtypes.astype(str),
            "Missing Values": raw_df.isnull().sum(),
            "Unique Values": raw_df.nunique(),
        })
        st.dataframe(summary_df, use_container_width=True)

    st.markdown("### Cleaning Options")
    c1, c2 = st.columns(2)
    with c1:
        drop_cols = st.multiselect(
            "Drop irrelevant columns (e.g., IDs):",
            options=raw_df.columns.tolist(),
        )
    with c2:
        missing_strategy = st.selectbox(
            "How to handle missing values:",
            ["Drop rows", "Fill numeric with mean, text with mode", "Fill with 0"],
        )

    cleaned_df = clean_data(raw_df, drop_cols=drop_cols, missing_strategy=missing_strategy)

    st.markdown(f"**Cleaned Preview** ({cleaned_df.shape[0]} rows × {cleaned_df.shape[1]} columns):")
    st.dataframe(cleaned_df.head(20), use_container_width=True)

    csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Cleaned CSV",
        data=csv_bytes,
        file_name=f"cleaned_{dataset_name}",
        mime="text/csv",
    )


# ==========================================
# TAB 2: VISUAL EDA (MATPLOTLIB)
# ==========================================
with tab2:
    st.subheader("Exploratory Data Analysis")

    numeric_cols = cleaned_df.select_dtypes(include="number").columns.tolist()
    all_cols = cleaned_df.columns.tolist()

    chart_type = st.selectbox(
        "Select Chart Type:",
        ["Histogram", "Scatter Plot", "Bar Chart", "Pie Chart"],
    )

    if chart_type == "Histogram":
        if not numeric_cols:
            st.warning("No numeric columns available for a histogram.")
        else:
            col_x = st.selectbox("Select numeric column:", numeric_cols)
            bins = st.slider("Number of bins:", 5, 50, 15)
            fig, ax = plt.subplots()
            ax.hist(cleaned_df[col_x], bins=bins, edgecolor="black")
            ax.set_title(f"Distribution of {col_x}")
            ax.set_xlabel(col_x)
            ax.set_ylabel("Count")
            st.pyplot(fig)
            plt.close(fig)

    elif chart_type == "Scatter Plot":
        if len(numeric_cols) < 2:
            st.warning("Need at least 2 numeric columns for a scatter plot.")
        else:
            sc1, sc2 = st.columns(2)
            col_x = sc1.selectbox("X-axis:", numeric_cols, index=0)
            col_y = sc2.selectbox("Y-axis:", numeric_cols, index=1)
            fig, ax = plt.subplots()
            ax.scatter(cleaned_df[col_x], cleaned_df[col_y], alpha=0.75)
            ax.set_title(f"{col_x} vs {col_y}")
            ax.set_xlabel(col_x)
            ax.set_ylabel(col_y)
            st.pyplot(fig)
            plt.close(fig)

    elif chart_type == "Bar Chart":
        col_x = st.selectbox("Select column (top 15 values shown):", all_cols)
        counts = cleaned_df[col_x].astype(str).value_counts().head(15)
        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values)
        ax.set_title(f"Count by {col_x}")
        ax.set_xlabel(col_x)
        ax.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    elif chart_type == "Pie Chart":
        col_x = st.selectbox("Select column (top 8 values shown):", all_cols)
        counts = cleaned_df[col_x].astype(str).value_counts().head(8)
        fig, ax = plt.subplots()
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
        ax.set_title(f"Share of {col_x}")
        st.pyplot(fig)
        plt.close(fig)


# ==========================================
# TAB 3: TRAIN & COMPARE MODELS
# ==========================================
with tab3:
    st.subheader("Train & Benchmark Models")

    if cleaned_df.shape[1] < 2:
        st.warning("Need at least 2 columns (1 feature + 1 target) to train models.")
    else:
        t1, t2, t3 = st.columns(3)
        with t1:
            target_col = st.selectbox(
                "Target column (to predict):",
                cleaned_df.columns.tolist(),
                index=len(cleaned_df.columns) - 1,
            )
        suggested_task = detect_task_type(cleaned_df[target_col])
        with t2:
            task_type = st.radio(
                "Task type:",
                ["Regression", "Classification"],
                index=0 if suggested_task == "Regression" else 1,
                horizontal=True,
            )
        with t3:
            test_size = st.slider("Test split size:", 0.10, 0.40, 0.20, 0.05)

        if task_type == "Regression":
            poly_degree = st.slider("Polynomial Regression Degree:", 2, 5, 3)
        else:
            tree_depth = st.slider("Decision Tree Max Depth:", 1, 15, 5)

        if st.button("🚀 Train & Compare Models", type="primary"):
            try:
                X_encoded, y, feature_columns, raw_feature_info = prepare_features(
                    cleaned_df, target_col
                )

                if task_type == "Regression":
                    results = train_regression_models(
                        X_encoded, y, test_size=test_size, degree=poly_degree
                    )
                else:
                    results = train_classification_models(
                        X_encoded, y, test_size=test_size, max_depth=tree_depth
                    )

                st.session_state["training_state"] = {
                    "task_type": task_type,
                    "target_col": target_col,
                    "results": results,
                    "feature_columns": feature_columns,
                    "raw_feature_info": raw_feature_info,
                }
                st.success("Models trained successfully!")
            except Exception as exc:
                st.error(f"Could not train models: {exc}")

        # Display results from session_state so they persist across clicks
        state = st.session_state.get("training_state")
        if state:
            st.markdown("---")
            results = state["results"]
            model_names = list(results.keys())
            cols = st.columns(len(model_names))

            if state["task_type"] == "Regression":
                best_name = max(model_names, key=lambda n: results[n]["r2"])
                st.info(f"🏆 Best Model: **{best_name}** (highest R² Score)")

                for idx, name in enumerate(model_names):
                    res = results[name]
                    with cols[idx]:
                        st.markdown(f"#### {name}")
                        st.metric("R² Score", f"{res['r2']:.4f}")
                        st.metric("Mean Squared Error", f"{res['mse']:.2f}")

                        fig, ax = plt.subplots()
                        ax.scatter(res["y_test"], res["y_pred"], alpha=0.75)
                        min_val = min(res["y_test"].min(), res["y_pred"].min())
                        max_val = max(res["y_test"].max(), res["y_pred"].max())
                        ax.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal Fit")
                        ax.set_xlabel("Actual")
                        ax.set_ylabel("Predicted")
                        ax.set_title(f"{name}: Actual vs Predicted")
                        ax.legend()
                        st.pyplot(fig)
                        plt.close(fig)

            else:
                best_name = max(model_names, key=lambda n: results[n]["accuracy"])
                st.info(f"🏆 Best Model: **{best_name}** (highest Accuracy)")

                for idx, name in enumerate(model_names):
                    res = results[name]
                    with cols[idx]:
                        st.markdown(f"#### {name}")
                        st.metric("Accuracy", f"{res['accuracy'] * 100:.2f}%")

                        fig, ax = plt.subplots()
                        disp = ConfusionMatrixDisplay(
                            confusion_matrix=res["confusion_matrix"],
                            display_labels=res["labels"],
                        )
                        disp.plot(ax=ax, colorbar=False)
                        ax.set_title(f"{name} Confusion Matrix")
                        st.pyplot(fig)
                        plt.close(fig)

                        with st.expander("Classification Report"):
                            st.code(res["report"])


# ==========================================
# TAB 4: LIVE PREDICTION & MODEL EXPORT
# ==========================================
with tab4:
    st.subheader("Live 'What-If' Prediction")
    state = st.session_state.get("training_state")

    if not state:
        st.info("Train your models in **Tab 3 (Train & Compare)** first, then come back here to predict!")
    else:
        results = state["results"]
        selected_model_name = st.selectbox("Choose trained model:", list(results.keys()))
        selected_model = results[selected_model_name]["model"]

        st.markdown(f"Enter values to predict **{state['target_col']}**:")

        user_inputs = {}
        input_cols = st.columns(2)
        for i, (col_name, info) in enumerate(state["raw_feature_info"].items()):
            with input_cols[i % 2]:
                if info["type"] == "numeric":
                    user_inputs[col_name] = st.number_input(
                        f"{col_name}",
                        value=float(info["default"]),
                    )
                else:
                    user_inputs[col_name] = st.selectbox(
                        f"{col_name}",
                        options=info["options"],
                    )

        if st.button("🔮 Predict", type="primary"):
            encoded_row = encode_single_input(user_inputs, state["feature_columns"])
            prediction = selected_model.predict(encoded_row)[0]

            if state["task_type"] == "Regression":
                st.success(f"Predicted **{state['target_col']}**: `{prediction:.2f}`")
            else:
                st.success(f"Predicted **{state['target_col']}**: `{prediction}`")

                if hasattr(selected_model, "predict_proba"):
                    probs = selected_model.predict_proba(encoded_row)[0]
                    classes = selected_model.classes_
                    prob_df = pd.DataFrame({
                        "Class": classes,
                        "Probability (%)": [round(p * 100, 2) for p in probs],
                    })
                    st.markdown("**Prediction Confidence:**")
                    st.dataframe(prob_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        buffer = io.BytesIO()
        joblib.dump(
            {
                "model": selected_model,
                "feature_columns": state["feature_columns"],
                "target_col": state["target_col"],
            },
            buffer,
        )
        buffer.seek(0)
        st.download_button(
            label="💾 Download Trained Model (.pkl)",
            data=buffer,
            file_name=f"{selected_model_name.lower().replace(' ', '_')}.pkl",
            mime="application/octet-stream",
        )