
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

st.set_page_config(page_title="Streamlit HW (Examples 05-11)", layout="wide")
st.title("Streamlit Examples 05 – 11")

tab5, tab6, tab7, tab8, tab11 = st.tabs([
    "05 Displaying Data",
    "06 Charts & Plots",
    "07 File Upload",
    "08 Session State",
    "11 Image Display",
])

# --- Example 05 ---
with tab5:
    np.random.seed(42)
    df = pd.DataFrame({
        "Name": ["Alice", "Bob", "Carol", "David", "Eve"],
        "Math": np.random.randint(50, 100, 5),
        "Science": np.random.randint(50, 100, 5),
        "English": np.random.randint(50, 100, 5),
        "Passed": np.random.choice([True, False], 5),
    })
    df["Average"] = ((df["Math"] + df["Science"] + df["English"]) / 3).round(1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Students", len(df))
    c2.metric("Passed", int(df["Passed"].sum()))
    c3.metric("Class Average", f"{df['Average'].mean():.1f}")

    st.dataframe(df, width="stretch")
    st.table(df.head(3))
    st.json({"model_name": "CNN", "epochs": 30, "batch_size": 32})

# --- Example 06 ---
with tab6:
    epochs = list(range(1, 21))
    history_df = pd.DataFrame({
        "Epoch": epochs,
        "Train Accuracy": np.linspace(0.5, 0.95, 20).clip(0, 1),
        "Val Accuracy": np.linspace(0.45, 0.88, 20).clip(0, 1),
    }).set_index("Epoch")
    st.line_chart(history_df)

    scores_df = pd.DataFrame({
        "Model": ["SVM", "KNN", "Random Forest", "CNN", "MobileNetV2"],
        "Accuracy": [72, 68, 75, 83, 91],
    })
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(
        data=scores_df,
        x="Model",
        y="Accuracy",
        hue="Model",
        palette="Blues_d",
        legend=False,
        ax=ax,
    )
    ax.set_ylim(0, 100)
    plt.tight_layout()
    st.pyplot(fig)

# --- Example 07 ---
with tab7:
    csv_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if csv_file is not None:
        up_df = pd.read_csv(csv_file)
        st.metric("Rows", up_df.shape[0])
        st.dataframe(up_df.head(), width="stretch")
        with st.expander("Column Statistics"):
            st.dataframe(up_df.describe(), width="stretch")
    else:
        st.info("Upload a CSV file to inspect it.")

# --- Example 08 ---
with tab8:
    if "counter" not in st.session_state:
        st.session_state.counter = 0

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Increment"):
            st.session_state.counter += 1
    with b2:
        if st.button("Decrement"):
            st.session_state.counter -= 1
    with b3:
        if st.button("Reset"):
            st.session_state.counter = 0

    st.metric("Current Count", st.session_state.counter)

# --- Example 11 ---
with tab11:
    img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if img_file is not None:
        image = Image.open(img_file)
        op = st.selectbox("Operation", ["Original", "Grayscale", "Flip Horizontal", "Blur", "Edge Detection"])
        if op == "Grayscale":
            result = ImageOps.grayscale(image)
        elif op == "Flip Horizontal":
            result = ImageOps.mirror(image)
        elif op == "Blur":
            result = image.filter(ImageFilter.GaussianBlur(radius=3))
        elif op == "Edge Detection":
            result = image.filter(ImageFilter.FIND_EDGES)
        else:
            result = image

        i1, i2 = st.columns(2)
        with i1:
            st.image(image, caption="Original", width="stretch")
        with i2:
            st.image(result, caption=op, width="stretch")
