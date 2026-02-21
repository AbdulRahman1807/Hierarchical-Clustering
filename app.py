import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Iris Clustering", layout="wide")


try:
    scaler = joblib.load("iris_scaler.pkl")
    centers = joblib.load("iris_centers.pkl")
except:
    st.error("Run model.py first to generate artifacts.")
    st.stop()


st.title("Iris Flower Segmentation")
st.write("Hierarchical Clustering using Agglomerative Method")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    sepal_length = st.number_input("Sepal Length (cm)", value=5.0, step=0.1)
    sepal_width = st.number_input("Sepal Width (cm)", value=3.5, step=0.1)

with col2:
    petal_length = st.number_input("Petal Length (cm)", value=1.4, step=0.1)
    petal_width = st.number_input("Petal Width (cm)", value=0.2, step=0.1)


if st.button("Assign Cluster"):

    input_data = np.array([[sepal_length,
                            sepal_width,
                            petal_length,
                            petal_width]])

    scaled_input = scaler.transform(input_data)

    distances = np.linalg.norm(centers - scaled_input, axis=1)
    cluster = np.argmin(distances)

    if cluster == 0:
        st.success("Cluster 0 → Likely Setosa-type characteristics")
    elif cluster == 1:
        st.warning("Cluster 1 → Likely Versicolor-type characteristics")
    else:
        st.error("Cluster 2 → Likely Virginica-type characteristics")