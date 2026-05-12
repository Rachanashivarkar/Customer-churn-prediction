import pandas as pd
import streamlit as st
import plotly.express as px

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Customer Churn & Sales Dashboard",
    layout="wide"
)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Navigation Panel")

page = st.sidebar.selectbox(
    "Choose Section",
    ["🏠 Overview", "📈 Sales Analysis", "🏆 Products", "🌍 Regions"]
)

st.sidebar.markdown("---")
st.sidebar.info("Customer Churn Prediction + Sales Analytics System")

# ---------------- LOAD DATA ----------------
churn = pd.read_csv("data/churn.csv", encoding="utf-8")
sales = pd.read_csv("data/sales.csv", encoding="cp1252")

# ---------------- CLEAN CHURN DATA ----------------
churn.columns = churn.columns.str.strip()
churn['Churn'] = churn['Churn'].astype(str).str.strip()

# Convert Yes/No → 1/0
churn['Churn'] = churn['Churn'].map({'Yes': 1, 'No': 0})

# Remove bad rows
churn = churn.dropna(subset=['Churn'])

# ---------------- CLEAN SALES DATA ----------------
sales['Order Date'] = pd.to_datetime(sales['Order Date'], errors='coerce')
sales = sales.dropna(subset=['Order Date'])

sales['month'] = sales['Order Date'].dt.to_period('M').astype(str)

# =====================================================
# 🏠 OVERVIEW
# =====================================================
if page == "🏠 Overview":

    st.title("📊 Business Intelligence Overview")

    # KPIs
    total_sales = sales['Sales'].sum()
    total_orders = sales.shape[0]
    total_customers = churn.shape[0]
    churn_rate = churn['Churn'].mean() * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("💰 Total Sales", f"{total_sales:,.0f}")
    col2.metric("🧾 Orders", total_orders)
    col3.metric("👥 Customers", total_customers)
    col4.metric("⚠️ Churn Rate", f"{churn_rate:.2f}%")

    # Insight alert
    if churn_rate > 30:
        st.error("⚠️ High churn detected! Immediate retention strategy required.")
    else:
        st.success("✅ Churn level is under control.")

    st.markdown("---")

    # Sales trend
    monthly = sales.groupby('month')['Sales'].sum().reset_index()

    fig = px.line(
        monthly,
        x='month',
        y='Sales',
        markers=True,
        title="📈 Monthly Sales Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 📈 SALES ANALYSIS
# =====================================================
elif page == "📈 Sales Analysis":

    st.title("📈 Sales Performance Analysis")

    monthly = sales.groupby('month')['Sales'].sum().reset_index()

    fig = px.line(monthly, x='month', y='Sales', markers=True)
    st.plotly_chart(fig, use_container_width=True)

    st.info("Seasonal patterns help in demand forecasting and planning.")

# =====================================================
# 🏆 PRODUCTS
# =====================================================
elif page == "🏆 Products":

    st.title("🏆 Top Products")

    top_products = sales.groupby('Product Name')['Sales'].sum().nlargest(10).reset_index()

    fig = px.bar(
        top_products,
        x='Product Name',
        y='Sales',
        color='Sales',
        title="Top 10 Products by Revenue"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success("Top products generate maximum revenue contribution.")

# =====================================================
# 🌍 REGIONS
# =====================================================
elif page == "🌍 Regions":

    st.title("🌍 Regional Performance")

    region_sales = sales.groupby('Region')['Sales'].sum().reset_index()

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.pie(region_sales, names='Region', values='Sales')
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.bar(region_sales, x='Region', y='Sales')
        st.plotly_chart(fig2, use_container_width=True)

    st.warning("Regional insights help identify strong and weak markets.")