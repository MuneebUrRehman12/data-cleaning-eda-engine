import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cleaner import DataCleaner
from eda import EDA


def load_file(file):
    if file.name.lower().endswith(".xlsx"):
        return pd.read_excel(file)
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, encoding="latin-1")


def show(figure):
    st.pyplot(figure)
    plt.close(figure)


st.set_page_config(page_title="Data Cleaning and EDA Engine", layout="wide")
st.title("Intelligent Data Cleaning and Automated EDA Engine")

file = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

st.sidebar.header("Cleaning options")
duplicates = st.sidebar.checkbox("Remove duplicate rows", value=True)
missing = st.sidebar.checkbox("Fill missing values", value=True)
outliers = st.sidebar.checkbox("Handle outliers", value=True)
limit = st.sidebar.slider("Z-score limit", 2.0, 4.0, 3.0, 0.1)
action = st.sidebar.radio("Outlier action", ["Cap values", "Remove rows"])

if file is None:
    st.info("Upload a file to begin.")
    st.stop()

try:
    raw = load_file(file)
except Exception as error:
    st.error(f"Could not read the file: {error}")
    st.stop()

if raw.empty:
    st.warning("The file has no data rows.")
    st.stop()

cleaner = DataCleaner(raw)
cleaned = cleaner.clean(duplicates, missing, outliers, limit, action)

first, second, third = st.columns(3)
first.metric("Quality score before", f"{cleaner.score_before} / 100")
second.metric("Quality score after", f"{cleaner.score_after} / 100")
third.metric("Rows", len(cleaned), len(cleaned) - len(raw))

data_tab, report_tab, eda_tab = st.tabs(["Before and After", "Cleaning Report", "EDA"])

with data_tab:
    left, right = st.columns(2)
    left.subheader("Before")
    left.dataframe(raw.astype(str))
    right.subheader("After")
    right.dataframe(cleaned)
    st.download_button("Download cleaned CSV", cleaned.to_csv(index=False), "cleaned_data.csv", "text/csv")

with report_tab:
    if cleaner.report:
        for line in cleaner.report:
            st.write("- " + line)
    else:
        st.write("No changes were needed.")

with eda_tab:
    eda = EDA(cleaned)
    st.subheader("Summary statistics")
    st.dataframe(eda.summary())
    columns = eda.numbers()
    if columns:
        column = st.selectbox("Choose a number column", columns)
        show(eda.histogram(column))
        show(eda.box_plot(column))
    if len(columns) > 1:
        show(eda.correlation())
