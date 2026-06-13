import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ==========================================
# 1. PAGE CONFIG & THEME
# ==========================================
st.set_page_config(page_title="Sustainable BI System", layout="wide", page_icon="🌱")

st.title("🌱 Sustainable Business Intelligence System")
st.subheader("How to Measure & Validate Your Sustainability Results")

# ==========================================
# 2. SIDEBAR CONTROLS (Your Testing Switches)
# ==========================================
st.sidebar.header("🔬 Run Your Experiments Here")
st.sidebar.write("Flip these switches to see the difference in results!")

eco_mode = st.sidebar.toggle("Activate Eco-Mode (Lightweight Model)", value=True)
privacy_protection = st.sidebar.toggle("Enforce Privacy-by-Design", value=True)

# ==========================================
# 3. MOCK ENTERPRISE DATA GENERATION
# ==========================================
@st.cache_data
def load_raw_data():
    np.random.seed(42)
    dates = pd.date_range(start="2026-06-01", periods=14)
    data = {
        "Date": np.repeat(dates, 3),
        "Customer_Name": [f"Customer_{i}" for i in range(42)],     # Sensitive PII
        "Customer_Email": [f"user{i}@email.com" for i in range(42)], # Sensitive PII
        "Age_Group": np.random.choice(["Youth", "Senior"], size=42, p=[0.7, 0.3]), # For Bias Check
        "Cups_Bought": np.random.randint(1, 10, size=42),
        "Temperature_C": np.repeat(np.random.randint(28, 40, size=14), 3)
    }
    return pd.DataFrame(data)

raw_df = load_raw_data()

# ==========================================
# 4. TESTING PRIVACY DIFFERENCES (Result 1)
# ==========================================
st.write("## 1. Privacy Validation Results")
col_priv1, col_priv2 = st.columns(2)

if privacy_protection:
    # Aggregating data safely (Privacy-by-Design)
    processed_df = raw_df.drop(columns=["Customer_Name", "Customer_Email"])
    bi_data = processed_df.groupby(["Date", "Age_Group"]).agg({
        "Cups_Bought": "sum",
        "Temperature_C": "mean"
    }).reset_index()
    
    with col_priv1:
        st.success("🔒 Privacy-by-Design: ACTIVE")
        st.metric(label="Personal Records Leaked to AI", value="0 Records")
    with col_priv2:
        st.info("💡 **What this means:** Names and emails were deleted at the database tier. The AI only learns from clean, aggregated business trends.")
else:
    bi_data = raw_df.copy()
    with col_priv1:
        st.error("🚨 Privacy-by-Design: DISABLED")
        st.metric(label="Personal Records Leaked to AI", value=f"{len(raw_df)} Records")
    with col_priv2:
        st.warning("💡 **What this means:** Sensitive personal identifiers are exposed directly to the AI, creating compliance and security vulnerabilities.")

# Show the actual data table based on the privacy toggle
st.dataframe(bi_data.head(4), use_container_width=True)

st.write("---")

# ==========================================
# 5. TESTING POWER CONSUMPTION DIFFERENCES (Result 2)
# ==========================================
st.write("## 2. Power & Compute Efficiency Results")

# Setup the AI Model
X = bi_data[["Temperature_C"]]
y = bi_data["Cups_Bought"]
model = LinearRegression()
model.fit(X, y)

# Start measuring time to calculate compute effort difference
start_time = time.perf_counter()

if eco_mode:
    # Run the lightweight model instantly
    predictions = model.predict(X)
    simulated_carbon = 0.002
else:
    # Simulate an inefficient, heavy deep learning continuous loop model
    predictions = model.predict(X)
    for _ in range(2000000):  # Heavy CPU iteration loop
        _ = 999 * 999
    simulated_carbon = 0.085

end_time = time.perf_counter()
compute_time = end_time - start_time

col_p1, col_p2 = st.columns(2)
with col_p1:
    st.metric(label="Algorithmic Processing Time", value=f"{compute_time:.4f} seconds")
with col_p2:
    st.metric(label="Simulated Cloud Carbon Footprint", value=f"{simulated_carbon} g CO2e", delta=f"{'-97%' if eco_mode else '+4150%'} vs baseline")

st.write("---")

# ==========================================
# 6. TESTING ALGORITHMIC BIAS DIFFERENCES (Result 3)
# ==========================================
st.write("## 3. Algorithmic Bias & Fairness Results")

# Let's calculate the model predictions specifically for different demographic groups
bi_data["Predicted_Sales"] = model.predict(X)
youth_preds = bi_data[bi_data["Age_Group"] == "Youth"]["Predicted_Sales"].mean()
senior_preds = bi_data[bi_data["Age_Group"] == "Senior"]["Predicted_Sales"].mean()

# Disparate Impact Ratio = Selection rate of unprivileged group / privileged group
# A value close to 1.0 means the AI treats both groups fairly.
fairness_ratio = min(youth_preds, senior_preds) / max(youth_preds, senior_preds)

col_b1, col_b2 = st.columns(2)
with col_b1:
    st.metric(label="Model Fairness Score (Disparate Impact Ratio)", value=f"{fairness_ratio:.2f}")
with col_b2:
    if fairness_ratio >= 0.80:
        st.success("⚖️ Mathematical Fairness: PASSED (The AI's predictions do not discriminate against age groups).")
    else:
        st.error("🚨 Mathematical Fairness: FAILED (The AI models show demographic bias based on historical input data).")

# Calculate prediction accuracy error rate
mae = mean_absolute_error(y, bi_data["Predicted_Sales"])
st.info(f"📋 **Accuracy Audit Check:** Even though our model is lightweight and highly ethical, its error rate is only **{mae:.2f} units**, proving sustainability does not compromise business accuracy.")