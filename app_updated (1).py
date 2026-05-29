# app.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score
import plotly.express as px
import io

st.set_page_config(page_title="SKU Clustering & 5S App", layout="wide")

st.title("SKU Clustering & 5S Implementation App")
st.write(
    "Upload your dataset, select numeric features, choose clustering algorithm, "
    "and get clusters + 5S suggestions for warehouse/retail optimization."
)

# -------------------------
# User input: item type and number of SKUs
# -------------------------
item_type = st.sidebar.selectbox(
    "What are you clustering?", ["SKU", "Warehouse items", "Retail items", "Other"]
)
num_sku = st.sidebar.number_input(
    f"Number of {item_type}s in dataset", min_value=1, step=1
)

# -------------------------
# File upload
# -------------------------
uploaded_file = st.sidebar.file_uploader(f"Upload {item_type} CSV / Excel file", type=["csv", "xlsx", "xls"])
if uploaded_file is None:
    st.warning("Please upload a file to proceed.")
    st.stop()

# Read uploaded file
try:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Error reading file: {e}")
    st.stop()

st.sidebar.markdown("**Preview of dataset**")
if st.sidebar.checkbox("Show raw data (first 10 rows)"):
    st.sidebar.dataframe(df.head(10))

# Ensure SKU_ID exists
if "SKU_ID" not in df.columns:
    df.insert(0, "SKU_ID", [f"{item_type}_{i+1:04d}" for i in range(len(df))])

# -------------------------
# Feature selection
# -------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("No numeric columns available for clustering. Make sure your file has numeric features.")
    st.stop()

st.sidebar.header("Select numeric features for clustering")
selected_features = st.sidebar.multiselect("Numeric features", numeric_cols, default=numeric_cols)
if len(selected_features) < 1:
    st.error("Select at least one numeric feature.")
    st.stop()

# -------------------------
# Clustering algorithm selection
# -------------------------
st.sidebar.header("Choose clustering algorithm")
algo = st.sidebar.selectbox("Algorithm", ["K-Means", "Hierarchical (Agglomerative)", "DBSCAN"])
if algo == "K-Means":
    n_clusters = st.sidebar.slider("n_clusters (K)", min_value=2, max_value=12, value=3)
    km_init = st.sidebar.selectbox("init", ["k-means++", "random"])
    km_random = st.sidebar.number_input("random_state", value=42, step=1)
elif algo == "Hierarchical (Agglomerative)":
    n_clusters = st.sidebar.slider("n_clusters", min_value=2, max_value=12, value=3)
    linkage = st.sidebar.selectbox("linkage", ["ward", "complete", "average", "single"])
else:  # DBSCAN
    eps = st.sidebar.slider("eps (distance)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    min_samples = st.sidebar.slider("min_samples", min_value=1, max_value=20, value=5)

# Scaling
scale_method = st.sidebar.selectbox("Scale features before clustering", ["StandardScaler", "None"])
run_button = st.sidebar.button("Run Clustering")

# -------------------------
# Run clustering
# -------------------------
if run_button:
    X = df[selected_features].copy()
    X = X.fillna(X.median())

    if scale_method == "StandardScaler":
        X_scaled = StandardScaler().fit_transform(X)
    else:
        X_scaled = X.values

    # Fit algorithm
    try:
        if algo == "K-Means":
            model = KMeans(n_clusters=n_clusters, init=km_init, random_state=int(km_random))
            labels = model.fit_predict(X_scaled)
        elif algo == "Hierarchical (Agglomerative)":
            model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
            labels = model.fit_predict(X_scaled)
        else:  # DBSCAN
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(X_scaled)
    except Exception as e:
        st.error(f"Clustering failed: {e}")
        st.stop()

    df["Cluster"] = labels

    st.subheader("SKU Clusters")
    st.dataframe(df[["SKU_ID", "Cluster"] + selected_features])

    # Silhouette
    if len(set(labels) - {-1}) > 1:
        sil_score = silhouette_score(X_scaled, labels)
        st.markdown(f"**Silhouette Score:** {sil_score:.3f}")

    # PCA for visualization
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    pca_df["Cluster"] = labels
    pca_df["SKU_ID"] = df["SKU_ID"]

    st.subheader("2D PCA Cluster Plot")
    fig = px.scatter(pca_df, x="PC1", y="PC2", color=pca_df["Cluster"].astype(str),
                     hover_data=["SKU_ID"], title="Clusters Visualization")
    st.plotly_chart(fig, use_container_width=True)

    # -------------------------
    # 5S suggestions
    # -------------------------
    st.subheader("5S Cluster Suggestions & Advantages")
    for cl in sorted(df["Cluster"].unique()):
        if cl == -1:
            st.write(f"Cluster {cl}: Outliers / review individually")
        else:
            st.write(f"""
            **Cluster {cl}**: Consider implementing 5S as follows:
            - **Sort:** Identify high-demand items and remove obsolete/slow SKUs.
            - **Set in Order:** Place frequently used SKUs close to dispatch.
            - **Shine:** Keep this area clean and organized.
            - **Standardize:** Create labels, color coding, and SOPs.
            - **Sustain:** Regularly audit to maintain efficiency.

            **Advantages:** Faster picking, reduced errors, better space utilization, improved workflow.
            """)

    # -------------------------
    # 5S Steps Overview
    # -------------------------
    st.subheader("Steps to implement 5S in warehouse")
    st.markdown("""
    1. **Sort (Seiri):** Remove unnecessary items and classify SKUs by importance.
    2. **Set in Order (Seiton):** Organize items for easy access based on cluster priority.
    3. **Shine (Seiso):** Clean and maintain the storage area regularly.
    4. **Standardize (Seiketsu):** Develop consistent procedures, labels, and layout rules.
    5. **Sustain (Shitsuke):** Conduct audits, reviews, and continuous improvement.
    """)

    # -------------------------
    # Download
    # -------------------------
    st.subheader("Download Clustered Data")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, file_name=f"{item_type}_clustered.csv", mime="text/csv")

else:
    st.info("Upload data, select features & algorithm, then click Run Clustering.")
