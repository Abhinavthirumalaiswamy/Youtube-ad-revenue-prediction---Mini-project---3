import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor


# 1. Configuration & Paths
st.set_page_config(page_title="YouTube Ad Revenue Estimator 2026", layout="wide")

FILE_PATH = r"C:\Users\H T Abhinav\Downloads\youtube_ad_revenue_dataset.csv"
MODEL_PATH = r"C:\Users\H T Abhinav\Downloads\youtube_pipeline.pkl"

FEATURES = ['views', 'likes', 'comments', 'watch_time_minutes', 'video_length_minutes', 
            'subscribers', 'category', 'device', 'country']
TARGET = 'ad_revenue_usd'
NUM_COLS = ['views', 'likes', 'comments', 'watch_time_minutes', 'video_length_minutes', 'subscribers']
CAT_COLS = ['category', 'device', 'country']

# 2. Data Loading & Model Training/Loading (Prediction Pipeline)

@st.cache_data
def load_data():
    """Loads the main dataset for the dashboard and training."""
    try:
        df = pd.read_csv(FILE_PATH)
        return df
    except FileNotFoundError:
        st.error(f"Dataset not found at: {FILE_PATH}")
        st.stop()

def train_and_save_model(df):
    """Trains a robust Random Forest Pipeline and saves it to a file."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUM_COLS),
            ('cat', OneHotEncoder(handle_unknown='ignore'), CAT_COLS)
        ])
    pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))])
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    # R2 Score displayed in console/logs if needed, not in UI without sidebar
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipeline, f)

@st.cache_resource
def load_prediction_model():
    """Loads the pre-trained prediction pipeline."""
    # Check if model exists, if not, train it using the loaded data
    if not os.path.exists(MODEL_PATH):
        st.warning("Model file not found. Training pipeline now...")
        train_and_save_model(load_data())
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

# Load core data and prediction model
df = load_data()
prediction_model = load_prediction_model()


# 3. Main Dashboard & Prediction Interface (No Sidebar)

st.title("📊 YouTube Ad Revenue Analysis & Estimator")

# Use Expander for Dashboard Analytics
with st.expander("Explore Dashboard Analytics"):
    # Metrics for the Dashboard Analysis (using simple Linear Regression for demo metrics)
    try:
        cat_rev = df.groupby('category')['ad_revenue_usd'].mean().reset_index()
        
        # Simple Linear Regression metrics
        X = np.arange(len(cat_rev)).reshape(-1, 1)
        y = cat_rev['ad_revenue_usd'].values
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model_dashboard = LinearRegression().fit(X_train_scaled, y_train)
        y_pred = model_dashboard.predict(X_test_scaled)
        
        st.subheader("📈 Dashboard Metrics (Simple LR)")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE", f"${mean_absolute_error(y_test, y_pred):,.2f}")
        m2.metric("R2 Score", f"{r2_score(y_test, y_pred):.4f}")
        m3.metric("RMSE", f"${root_mean_squared_error(y_test, y_pred):,.2f}")

        tab1, tab2, tab3 = st.tabs(["Regression Analysis", "Revenue Distribution", "Statistical Overview"])

        with tab1:
            fig, ax = plt.subplots(figsize=(10, 5))
            y_line = model_dashboard.predict(scaler.transform(X))
            ax.scatter(cat_rev['category'], y, color='blue', label='Actual')
            ax.plot(cat_rev['category'], y_line, color='red', label='Trend')
            plt.xticks(rotation=45)
            ax.set_ylabel("USD")
            st.pyplot(fig)

        with tab2:
            col_a, col_b = st.columns(2)
            with col_a:
                fig2, ax2 = plt.subplots()
                sns.barplot(data=cat_rev, x='category', y='ad_revenue_usd', palette='viridis', ax=ax2)
                plt.xticks(rotation=45)
                st.pyplot(fig2)
            with col_b:
                fig3, ax3 = plt.subplots()
                ax3.pie(cat_rev['ad_revenue_usd'], labels=cat_rev['category'], autopct='%1.1f%%', wedgeprops={'width':0.3})
                st.pyplot(fig3)

        with tab3:
            st.subheader("Numeric Correlation Matrix")
            st.dataframe(df.select_dtypes(include=[np.number]).corr(), use_container_width=True)
            
    except Exception as e:
        st.error(f"Error displaying dashboard analytics: {e}")

st.markdown("---")

# Prediction View
st.header('💰 Revenue Estimator')

c1, c2 = st.columns(2)
with c1:
    views = st.number_input('Views', min_value=0, value=10000)
    likes = st.number_input('Likes', min_value=0, value=500)
    comments = st.number_input('Comments', min_value=0, value=20)
    watch_time = st.number_input('Watch Time (minutes)', min_value=0.0, value=1000.0)
    video_len = st.number_input('Video Length (minutes)', min_value=0.0, value=10.0)

with c2:
    subs = st.number_input('Subscribers', min_value=0, value=1000)
    category = st.selectbox('Category', sorted(df.category.unique()))
    device = st.selectbox('Device', sorted(df.device.unique()))
    country = st.selectbox('Country', sorted(df.country.unique()))

if st.button('PREDICT REVENUE'):
    # Create input DataFrame with correct column names for the pipeline
    input_df = pd.DataFrame([[
        views, likes, comments, watch_time, video_len,
        subs, category, device, country
    ]], columns=FEATURES)

    # Predict using the loaded robust pipeline
    revenue = prediction_model.predict(input_df)[0]
    st.success(f"💵 Estimated Ad Revenue: **${revenue:,.2f}**")















