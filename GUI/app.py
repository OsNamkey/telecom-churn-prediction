"""Customer churn dashboard.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Prediction"))
from churn_utils import CATEGORIES, REQUIRED, add_features, clean, load_models, predict_all  # noqa: E402

TEAL, CORAL, INK = "#0F7C8C", "#E4572E", "#1F2A37"
st.set_page_config(page_title="Churn Desk", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600&family=Outfit:wght@300;400;600&display=swap');
html, body, p, label, li, button, input {font-family:'Outfit',sans-serif !important;}
h1, h2, h3 {font-family:'Fraunces',serif !important; color:#1F2A37;}
.hero {background:#1F2A37; border-left:10px solid #E4572E; padding:22px 28px; border-radius:4px; margin-bottom:14px;}
.hero h1 {color:#fff; margin:0; padding:0;} .hero p {color:#C9D1DB; margin:6px 0 0;}
[data-testid="stMetric"] {border-top:4px solid #0F7C8C; background:#F4F6F8; padding:12px 16px;}
</style>
<div class="hero"><h1>Churn Desk</h1><p>Upload a customer file to clean it, explore it and see who may leave.</p></div>
""", unsafe_allow_html=True)


@st.cache_resource
def get_models():
    return load_models(ROOT / "Models")


try:
    models, prep = get_models()
except Exception as error:
    st.error(f"Could not load the saved models. {error}")
    st.stop()


def read_upload(file):
    if not file.name.lower().endswith(".csv"):
        raise ValueError("Wrong file type. Please upload a .csv file.")
    if file.size == 0:
        raise ValueError("The file is empty.")
    try:
        data = pd.read_csv(file)
    except (pd.errors.ParserError, UnicodeDecodeError):
        raise ValueError("This file is not a readable CSV table.")
    except pd.errors.EmptyDataError:
        raise ValueError("The file is empty.")
    if data.empty:
        raise ValueError("The file has column names but no rows.")
    return data


tab_file, tab_one = st.tabs(["Analyse a file", "Predict one customer"])

with tab_file:
    upload = st.file_uploader("Choose a data file (CSV)")
    if upload is None:
        st.info("No file yet. Try Dataset/modified_dataset.csv to see the cleaning work.")
    else:
        try:
            raw = read_upload(upload)
            data, log = clean(raw)
            results = predict_all(data, models, prep)
        except ValueError as error:
            st.error(str(error))
        else:
            featured = add_features(data)
            risk = results["Logistic Regression - risk %"]
            a, b, c, d = st.columns(4)
            a.metric("Customers", f"{len(data):,}")
            b.metric("Average tenure (months)", f"{data.tenure.mean():.1f}")
            c.metric("Average monthly bill", f"{data.MonthlyCharges.mean():.2f}")
            d.metric("Predicted to leave", f"{(results['Logistic Regression'] == 'Will leave').mean():.1%}")

            left, right = st.columns([3, 2])
            left.subheader("Data preview")
            left.dataframe(raw.head(10), hide_index=True)
            right.subheader("Cleaning steps applied")
            right.dataframe(pd.DataFrame(log, columns=["Step", "Count"]), hide_index=True)

            st.subheader("Key statistics")
            st.dataframe(featured[["tenure", "MonthlyCharges", "TotalCharges", "NumServices"]]
                         .describe().round(2))

            st.subheader("Charts")
            one, two = st.columns(2)
            fig, ax = plt.subplots(figsize=(6, 3.8))
            sns.histplot(data.tenure, bins=36, color=TEAL, ax=ax)
            ax.set(title="How long customers have stayed", xlabel="Tenure (months)", ylabel="Customers")
            one.pyplot(fig)
            fig, ax = plt.subplots(figsize=(6, 3.8))
            by_contract = risk.groupby(data.Contract).mean()
            ax.bar(by_contract.index, by_contract.values, color=CORAL)
            ax.set(title="Average predicted risk by contract", xlabel="Contract", ylabel="Risk (%)")
            two.pyplot(fig)
            plt.close("all")

            st.subheader("Model results")
            st.caption("Scores measured on the test data when the models were trained.")
            x, y = st.columns(2)
            x.dataframe(prep["test_results"].round(3))
            y.dataframe(prep["cluster_scores"].round(3))
            table = pd.concat([data[["tenure", "Contract", "MonthlyCharges"]], results], axis=1)
            table = table.sort_values("Logistic Regression - risk %", ascending=False)
            st.markdown("**Highest-risk customers first**")
            st.dataframe(table.head(100), hide_index=True)
            st.download_button("Download all predictions", table.to_csv(index=False),
                               "predictions.csv", "text/csv")

with tab_one:
    with st.form("customer"):
        cols = st.columns(3)
        values = {}
        # example values: a new fiber customer on a monthly contract
        start = {"InternetService": "Fiber optic", "PaymentMethod": "Electronic check"}
        for i, name in enumerate(REQUIRED):
            box = cols[i % 3]
            if name in CATEGORIES:
                options = CATEGORIES[name]
                values[name] = box.selectbox(name, options, index=options.index(start.get(name, options[0])))
            elif name == "tenure":
                values[name] = box.number_input("tenure (months)", 0, 72, 3)
            else:
                values[name] = box.number_input(name, 15.0, 150.0, 95.0)
        sent = st.form_submit_button("Predict", type="primary")
    if sent:
        values["TotalCharges"] = values["tenure"] * values["MonthlyCharges"]
        data, _ = clean(pd.DataFrame([values]))
        line = predict_all(data, models, prep).iloc[0]
        st.subheader("Prediction")
        one, two, three, four = st.columns(4)
        for box, name in [(one, "Logistic Regression"), (two, "Random Forest")]:
            box.metric(name, line[name])
            box.caption(f"Risk of leaving: {line[name + ' - risk %']}%")
        three.metric("K-Means group", line["K-Means group"])
        four.metric("Gaussian Mixture group", line["Gaussian Mixture group"])
