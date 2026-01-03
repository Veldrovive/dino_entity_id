import streamlit as st
import pandas as pd
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Example Dashboard",
    page_icon="📊",
    layout="wide"
)

# Title and description
st.title("📊 Example Streamlit Dashboard")
st.markdown("""
This is a simple example of a Streamlit application. 
It demonstrates how to display metrics, charts, and interactive widgets.
""")

# Sidebar for user input
st.sidebar.header("Settings")
option = st.sidebar.selectbox(
    "Choose a chart type:",
    ("Line Chart", "Bar Chart", "Area Chart")
)

num_points = st.sidebar.slider("Number of data points", 10, 100, 50)

# Generate dummy data
data = pd.DataFrame(
    np.random.randn(num_points, 3),
    columns=['A', 'B', 'C']
)

# Main content area
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Total Points", value=num_points)

with col2:
    st.metric(label="Average Value", value=f"{data.mean().mean():.2f}")

with col3:
    st.metric(label="Max Value", value=f"{data.max().max():.2f}")

st.divider()

# Display the chart based on sidebar selection
st.subheader(f"{option} of Random Data")

if option == "Line Chart":
    st.line_chart(data)
elif option == "Bar Chart":
    st.bar_chart(data)
elif option == "Area Chart":
    st.area_chart(data)

# Display the raw data
with st.expander("View Raw Data"):
    st.dataframe(data)
