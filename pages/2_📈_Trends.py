import streamlit as st
import pandas as pd

st.title("Global E-commerce Trends")
st.write("Fetching latest trends from Amazon & Market Data...")

# Sample Data (Can be replaced with a Scraper API call)
data = {"Product": ["Smart Watch", "Air Fryer", "Yoga Mat"], "Trend %": [85, 92, 60]}
df = pd.DataFrame(data)

st.bar_chart(df.set_index("Product"))
st.table(df)