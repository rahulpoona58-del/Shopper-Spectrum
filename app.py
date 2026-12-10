
import streamlit as st
import pandas as pd
import joblib
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛍️",
    layout="wide"
)

@st.cache_resource
def load_models():
    scaler = joblib.load("models/rfm_scaler.pkl")
    kmeans_model = joblib.load("models/kmeans_model.pkl")
    sparse_matrix = load_npz("models/product_customer_sparse.npz")
    product_names = joblib.load("models/product_names.pkl")
    segment_names = joblib.load("models/segment_names.pkl")

    return scaler, kmeans_model, sparse_matrix, product_names, segment_names

try:
    scaler, kmeans_model, sparse_matrix, product_names, segment_names = load_models()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

st.title("🛍️ Shopper Spectrum")
st.subheader("Customer Segmentation & Product Recommendation System")
st.markdown(
    "An E-Commerce Retail Analytics application "
    "powered by Machine Learning."
)
st.divider()

tab1, tab2 = st.tabs([
    "🎯 Customer Segmentation",
    "🛒 Product Recommendations"
])

with tab1:
    st.header("Customer Segmentation")
    st.write("Enter customer purchasing details to predict the customer's segment.")

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input("Recency (Days)", min_value=0, value=30)

    with col2:
        frequency = st.number_input("Frequency (Transactions)", min_value=1, value=5)

    with col3:
        monetary = st.number_input("Monetary (Total Spending)", min_value=0.01, value=500.0)

    if st.button("Predict Customer Segment", use_container_width=True):
        customer_data = pd.DataFrame(
            [[recency, frequency, monetary]],
            columns=["Recency", "Frequency", "Monetary"]
        )

        try:
            scaled_data = scaler.transform(customer_data)
            cluster = int(kmeans_model.predict(scaled_data)[0])
            segment = segment_names.get(cluster, "Unknown Segment")

            st.success(f"Predicted Customer Segment: {segment}")
            st.metric("Cluster Number", cluster)

        except Exception as e:
            st.error(f"Prediction Error: {e}")

with tab2:
    st.header("Product Recommendation System")
    st.write("Enter a product name to discover five similar products.")

    product_name = st.text_input(
        "Enter Product Name",
        placeholder="Example: 4 PURPLE FLOCK DINNER CANDLES"
    )

    if st.button("Get Recommendations", use_container_width=True):

        if not product_name.strip():
            st.warning("Please enter a product name.")

        else:
            product_lookup = {
                str(name).strip().casefold(): index
                for index, name in enumerate(product_names)
            }

            search_name = product_name.strip().casefold()

            if search_name in product_lookup:
                product_index = product_lookup[search_name]

                similarities = cosine_similarity(
                    sparse_matrix[product_index],
                    sparse_matrix
                ).flatten()

                similarities[product_index] = -1

                top_indices = similarities.argsort()[::-1][:5]

                st.success("Top 5 Recommended Products")

                for i, index in enumerate(top_indices, start=1):
                    st.write(f"**{i}. {product_names[index]}**")
                    st.caption(
                        f"Similarity Score: {similarities[index]:.4f}"
                    )

            else:
                st.error(
                    "Product not found. Please enter an exact product name "
                    "from the dataset."
                )

st.divider()

st.caption(
    "Shopper Spectrum | Customer Segmentation "
    "& Product Recommendations | E-Commerce Analytics"
)
