# ============================================================
#   HOUSE PRICE PREDICTION — FULL UPGRADED SYSTEM
#   ✅ XGBoost Model
#   ✅ Streamlit Web App
#   ✅ Works with Fake Data OR Kaggle CSV
#
#   HOW TO RUN:
#     pip install pandas scikit-learn matplotlib seaborn xgboost streamlit
#     streamlit run house_price_app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

import warnings
warnings.filterwarnings("ignore")


# ── PAGE CONFIG ───────────────────────────────────────────────
st.set_page_config(
    page_title="🏠 House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.markdown("**Powered by XGBoost, Random Forest & Linear Regression**")
st.markdown("---")


# ── SIDEBAR ───────────────────────────────────────────────────
st.sidebar.title("⚙️ Settings")
data_source = st.sidebar.radio(
    "Choose Data Source:",
    ["📊 Use Sample Data (Fake)", "📁 Upload Kaggle CSV (train.csv)"]
)


# ── LOAD DATA ─────────────────────────────────────────────────
@st.cache_data
def generate_fake_data():
    np.random.seed(42)
    n = 500
    area     = np.random.randint(500, 5000, n)
    bedrooms = np.random.randint(1, 6, n)
    bathrooms= np.random.randint(1, 4, n)
    age      = np.random.randint(1, 50, n)
    garage   = np.random.randint(0, 3, n)
    distance = np.random.uniform(1, 30, n)
    floor    = np.random.randint(1, 4, n)
    price    = np.abs(
        area * 120 + bedrooms * 15000 + bathrooms * 10000
        - age * 500 - distance * 3000 + garage * 8000
        + floor * 5000 + np.random.normal(0, 15000, n)
    ).astype(int)
    return pd.DataFrame({
        "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
        "house_age_years": age, "garage_spaces": garage,
        "distance_from_city": distance, "floors": floor, "price": price
    })


def load_kaggle_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    features = ["GrLivArea","BedroomAbvGr","FullBath","HalfBath",
                "GarageCars","TotalBsmtSF","YearBuilt","OverallQual",
                "OverallCond","LotArea"]
    data = df[features + ["SalePrice"]].copy()
    data.columns = ["area_sqft","bedrooms","bathrooms","half_bath",
                    "garage_spaces","basement_sqft","year_built",
                    "overall_quality","overall_condition","lot_area","price"]
    data.fillna(data.median(), inplace=True)
    return data


# ── LOAD BASED ON SELECTION ───────────────────────────────────
if data_source == "📁 Upload Kaggle CSV (train.csv)":
    uploaded = st.sidebar.file_uploader("Upload train.csv", type=["csv"])
    if uploaded:
        df = load_kaggle_data(uploaded)
        st.sidebar.success(f"✅ Loaded {len(df)} real houses!")
    else:
        st.sidebar.info("👆 Upload train.csv from Kaggle")
        st.info("⬆️ Please upload your Kaggle train.csv file in the sidebar to continue.")
        st.stop()
else:
    df = generate_fake_data()
    st.sidebar.success(f"✅ Sample data: {len(df)} houses")


feature_cols = [c for c in df.columns if c != "price"]


# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["📊 Data Explorer", "🤖 Model Training", "🏠 Predict Price"])


# ══════════════════════════════════════════════════════════════
# TAB 1 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Houses",   f"{len(df):,}")
    col2.metric("Features",       len(feature_cols))
    col3.metric("Avg Price",      f"${df['price'].mean():,.0f}")
    col4.metric("Price Range",    f"${df['price'].min():,.0f} – ${df['price'].max():,.0f}")

    st.subheader("Raw Data (first 10 rows)")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("📈 Basic Statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)

    # Charts
    st.subheader("📉 Visualizations")
    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df["price"] / 1000, bins=35, color="steelblue", edgecolor="white")
        ax.set_title("Price Distribution")
        ax.set_xlabel("Price ($1000s)")
        ax.set_ylabel("Count")
        st.pyplot(fig)
        plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(df["area_sqft"], df["price"] / 1000, alpha=0.3, color="coral")
        ax.set_title("Area vs Price")
        ax.set_xlabel("Area (sq ft)")
        ax.set_ylabel("Price ($1000s)")
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.subheader("🔗 Feature Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════
# TAB 2 — MODEL TRAINING
# ══════════════════════════════════════════════════════════════
with tab2:
    st.header("🤖 Train & Compare Models")

    test_size = st.slider("Test Set Size (%)", 10, 40, 20) / 100
    n_trees   = st.slider("Number of Trees (Random Forest & XGBoost)", 50, 300, 100)

    if st.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training models... please wait ⏳"):

            X = df[feature_cols]
            y = df["price"]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )

            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train)
            X_test_sc  = scaler.transform(X_test)

            # --- Linear Regression ---
            lr = LinearRegression()
            lr.fit(X_train_sc, y_train)
            lr_pred = lr.predict(X_test_sc)

            # --- Random Forest ---
            rf = RandomForestRegressor(n_estimators=n_trees, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train)
            rf_pred = rf.predict(X_test)

            # --- XGBoost ---
            xgb = XGBRegressor(n_estimators=n_trees, learning_rate=0.1,
                               max_depth=6, random_state=42, verbosity=0)
            xgb.fit(X_train, y_train)
            xgb_pred = xgb.predict(X_test)

            # Save to session state for use in Tab 3
            st.session_state["models"]   = {"lr": lr, "rf": rf, "xgb": xgb}
            st.session_state["scaler"]   = scaler
            st.session_state["features"] = feature_cols

        # ── Results ──
        st.success("✅ All models trained successfully!")
        st.subheader("📊 Model Comparison")

        results = pd.DataFrame({
            "Model": ["Linear Regression", "Random Forest", "🏆 XGBoost"],
            "R² Score": [
                round(r2_score(y_test, lr_pred), 4),
                round(r2_score(y_test, rf_pred), 4),
                round(r2_score(y_test, xgb_pred), 4),
            ],
            "MAE ($)": [
                f"${mean_absolute_error(y_test, lr_pred):,.0f}",
                f"${mean_absolute_error(y_test, rf_pred):,.0f}",
                f"${mean_absolute_error(y_test, xgb_pred):,.0f}",
            ],
        })
        st.dataframe(results, use_container_width=True, hide_index=True)

        # ── Actual vs Predicted Charts ──
        st.subheader("📈 Actual vs Predicted Prices")
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        for ax, preds, name, color in zip(
            axes,
            [lr_pred, rf_pred, xgb_pred],
            ["Linear Regression", "Random Forest", "XGBoost"],
            ["steelblue", "seagreen", "darkorange"]
        ):
            r2 = r2_score(y_test, preds)
            ax.scatter(y_test / 1000, preds / 1000, alpha=0.4, color=color, s=20)
            ax.plot([y_test.min()/1000, y_test.max()/1000],
                    [y_test.min()/1000, y_test.max()/1000], "r--", lw=1.5)
            ax.set_title(f"{name}\nR² = {r2:.4f}")
            ax.set_xlabel("Actual ($1000s)")
            ax.set_ylabel("Predicted ($1000s)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Feature Importance (XGBoost) ──
        st.subheader("🔍 Feature Importance (XGBoost)")
        imp = pd.Series(xgb.feature_importances_, index=feature_cols).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        imp.plot(kind="bar", ax=ax, color="darkorange", edgecolor="white")
        ax.set_title("XGBoost Feature Importance")
        ax.set_ylabel("Score")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    else:
        st.info("👆 Click **Train All Models** to start training!")


# ══════════════════════════════════════════════════════════════
# TAB 3 — PREDICT PRICE
# ══════════════════════════════════════════════════════════════
with tab3:
    st.header("🏠 Predict House Price")

    if "models" not in st.session_state:
        st.warning("⚠️ Please go to **Model Training** tab and train the models first!")
    else:
        st.markdown("Fill in the house details below and click **Predict**!")

        feat = st.session_state["features"]

        # Dynamically generate input fields based on features
        input_data = {}
        cols = st.columns(2)

        labels = {
            "area_sqft"          : ("Living Area (sq ft)", 500, 6000, 1800),
            "bedrooms"           : ("Bedrooms", 1, 10, 3),
            "bathrooms"          : ("Full Bathrooms", 1, 5, 2),
            "half_bath"          : ("Half Bathrooms", 0, 3, 1),
            "house_age_years"    : ("House Age (years)", 1, 100, 10),
            "garage_spaces"      : ("Garage Spaces", 0, 4, 1),
            "distance_from_city" : ("Distance from City (km)", 1, 50, 5),
            "floors"             : ("Number of Floors", 1, 4, 2),
            "basement_sqft"      : ("Basement Area (sq ft)", 0, 3000, 800),
            "year_built"         : ("Year Built", 1900, 2024, 2005),
            "overall_quality"    : ("Overall Quality (1-10)", 1, 10, 7),
            "overall_condition"  : ("Overall Condition (1-10)", 1, 10, 6),
            "lot_area"           : ("Lot Area (sq ft)", 1000, 50000, 8000),
        }

        for i, f in enumerate(feat):
            col = cols[i % 2]
            if f in labels:
                label, mn, mx, default = labels[f]
                if f in ["year_built", "overall_quality", "overall_condition",
                         "bedrooms", "bathrooms", "half_bath", "garage_spaces",
                         "floors", "house_age_years"]:
                    input_data[f] = col.number_input(label, min_value=mn, max_value=mx, value=default, step=1)
                else:
                    input_data[f] = col.number_input(label, min_value=float(mn), max_value=float(mx), value=float(default))
            else:
                input_data[f] = col.number_input(f, value=0.0)

        if st.button("💰 Predict Price", type="primary"):
            models  = st.session_state["models"]
            scaler  = st.session_state["scaler"]

            new_house    = pd.DataFrame([input_data])
            new_scaled   = scaler.transform(new_house)

            lr_price  = models["lr"].predict(new_scaled)[0]
            rf_price  = models["rf"].predict(new_house)[0]
            xgb_price = models["xgb"].predict(new_house)[0]
            avg_price = np.mean([lr_price, rf_price, xgb_price])

            st.markdown("---")
            st.subheader("💰 Predicted Price Results")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Linear Regression", f"${lr_price:,.0f}")
            c2.metric("Random Forest",      f"${rf_price:,.0f}")
            c3.metric("XGBoost",            f"${xgb_price:,.0f}")
            c4.metric("🏆 Best Estimate",   f"${avg_price:,.0f}")

            # Bar chart of predictions
            fig, ax = plt.subplots(figsize=(7, 4))
            models_list  = ["Linear Reg", "Random Forest", "XGBoost", "Average"]
            prices       = [lr_price, rf_price, xgb_price, avg_price]
            colors       = ["steelblue", "seagreen", "darkorange", "crimson"]
            bars = ax.bar(models_list, [p/1000 for p in prices], color=colors, edgecolor="white")
            ax.set_title("Price Predictions by Model")
            ax.set_ylabel("Predicted Price ($1000s)")
            for bar, price in zip(bars, prices):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                        f"${price/1000:.0f}K", ha="center", va="bottom", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

            st.success(f"🎯 Best Estimate for your house: **${avg_price:,.0f}**")


# ── FOOTER ───────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built with ❤️ using **Streamlit + XGBoost + Random Forest + Linear Regression** | "
    "Beginner ML Project"
)