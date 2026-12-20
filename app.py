import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from PIL import Image, ImageFilter, ImageOps

st.set_page_config(
    page_title="Streamlit Examples 05–11",
    page_icon="📊",
    layout="wide",
)

st.title("Streamlit Examples 05 – 11")
st.caption("ملاحظة: Example 09 مطابق لفكرة Session State في Example 08.")

tab5, tab6, tab7, tab8, tab11 = st.tabs([
    "05 Displaying Data",
    "06 Charts & Plots",
    "07 File Upload",
    "08/09 Session State",
    "11 Image Display",
])

# =========================================================
# Example 05: Displaying Data
# =========================================================
with tab5:
    np.random.seed(42)
    df = pd.DataFrame({
        "Name": ["Alice", "Bob", "Carol", "David", "Eve",
                 "Frank", "Grace", "Henry", "Iris", "Jack"],
        "Math": np.random.randint(50, 100, 10),
        "Science": np.random.randint(50, 100, 10),
        "English": np.random.randint(50, 100, 10),
        "Grade": np.random.choice(["A", "B", "C"], 10),
        "Passed": np.random.choice([True, False], 10),
    })
    df["Average"] = ((df["Math"] + df["Science"] + df["English"]) / 3).round(1)

    st.subheader("1 — Sample Dataset")
    st.dataframe(df, width="stretch")

    st.subheader("2 — Interactive Table & Highlighting")
    st.dataframe(
        df[["Name", "Math", "Science", "English", "Average"]]
        .style.highlight_max(axis=0, color="lightgreen")
        .highlight_min(axis=0, color="lightsalmon")
        .format(precision=1),
        width="stretch",
        height=300,
    )

    st.subheader("3 — Static Table (Top 5)")
    st.table(df[["Name", "Math", "Science", "English", "Average"]].head(5))

    st.subheader("4 — Metric Cards")
    c1, c2, c3, c4 = st.columns(4)
    passed_count = int(df["Passed"].sum())
    c1.metric("Total Students", len(df))
    c2.metric("Passed", passed_count, delta=f"+{passed_count} this term")
    c3.metric("Class Average", f"{df['Average'].mean():.1f}", delta="+2.3 vs last term")
    c4.metric("Highest Score", int(df["Average"].max()), delta="-1 vs last term")

    st.subheader("5 — Sidebar Filtering")
    with st.sidebar:
        st.header("🔍 Filter Data (Ex 05)")
        grade_filter = st.multiselect(
            "Filter by Grade",
            options=sorted(df["Grade"].unique()),
            default=sorted(df["Grade"].unique()),
            key="ex05_grades",
        )
        min_avg = st.slider("Minimum Average Score", 50, 100, 50, key="ex05_min_avg")
        passed_only = st.checkbox("Show passed students only", key="ex05_passed")

    filtered_df = df[df["Grade"].isin(grade_filter)]
    filtered_df = filtered_df[filtered_df["Average"] >= min_avg]
    if passed_only:
        filtered_df = filtered_df[filtered_df["Passed"]]

    st.write(f"Showing **{len(filtered_df)}** of **{len(df)}** students:")
    st.dataframe(filtered_df, width="stretch")

    st.subheader("6 — JSON Display")
    model_config = {
        "model_name": "CNN",
        "input_size": [64, 64, 3],
        "num_classes": 5,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "epochs": 30,
        "batch_size": 32,
    }
    st.json(model_config)

# =========================================================
# Example 06: Charts & Plots
# =========================================================
with tab6:
    np.random.seed(42)
    epochs = list(range(1, 21))
    train_acc = (np.linspace(0.5, 0.95, 20) + np.random.normal(0, 0.02, 20)).clip(0, 1)
    val_acc = (np.linspace(0.45, 0.88, 20) + np.random.normal(0, 0.03, 20)).clip(0, 1)
    train_loss = (np.linspace(1.2, 0.2, 20) + np.random.normal(0, 0.05, 20)).clip(0)
    val_loss = (np.linspace(1.3, 0.35, 20) + np.random.normal(0, 0.05, 20)).clip(0)

    history_df = pd.DataFrame({
        "Epoch": epochs,
        "Train Accuracy": train_acc,
        "Val Accuracy": val_acc,
        "Train Loss": train_loss,
        "Val Loss": val_loss,
    }).set_index("Epoch")

    st.subheader("1 — Built-in Line Chart")
    st.line_chart(history_df[["Train Accuracy", "Val Accuracy"]])

    st.subheader("2 — Built-in Bar Chart")
    model_results = pd.DataFrame(
        {"Accuracy": [0.72, 0.68, 0.75, 0.83, 0.91]},
        index=["SVM", "KNN", "Random Forest", "CNN", "MobileNetV2"],
    )
    st.bar_chart(model_results)

    st.subheader("3 — Built-in Area Chart")
    st.area_chart(history_df[["Train Loss", "Val Loss"]])

    st.subheader("4 — Matplotlib Subplots")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, train_acc, label="Train", color="blue", linewidth=2)
    axes[0].plot(epochs, val_acc, label="Validation", color="orange", linewidth=2, linestyle="--")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, train_loss, label="Train", color="blue", linewidth=2)
    axes[1].plot(epochs, val_loss, label="Validation", color="orange", linewidth=2, linestyle="--")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("5 — Seaborn Barplot")
    scores_df = pd.DataFrame({
        "Model": ["SVM", "KNN", "Random Forest", "CNN", "MobileNetV2"],
        "Accuracy": [72, 68, 75, 83, 91],
    })
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    sns.barplot(
        data=scores_df,
        x="Model",
        y="Accuracy",
        hue="Model",
        palette="Blues_d",
        legend=False,
        ax=ax2,
    )
    ax2.set_title("Model Accuracy Comparison", fontsize=14)
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(0, 100)
    for bar, acc in zip(ax2.patches, scores_df["Accuracy"]):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{acc}%",
            ha="center",
            fontsize=11,
        )
    plt.tight_layout()
    st.pyplot(fig2)

    st.subheader("6 — Live Chart Connected to Widgets")
    col_e, col_t = st.columns(2)
    num_epochs = col_e.slider("Number of epochs to show", 1, 20, 20, key="ex06_epochs")
    chart_type = col_t.radio("Chart type", ["Accuracy", "Loss"], key="ex06_type")
    filtered_hist = history_df.head(num_epochs)
    if chart_type == "Accuracy":
        st.line_chart(filtered_hist[["Train Accuracy", "Val Accuracy"]])
    else:
        st.line_chart(filtered_hist[["Train Loss", "Val Loss"]])

# =========================================================
# Example 07: File Upload
# =========================================================
with tab7:
    st.subheader("1 — Upload a CSV File")
    csv_file = st.file_uploader("Upload a CSV file", type=["csv"], key="ex07_csv")
    if csv_file is not None:
        up_df = pd.read_csv(csv_file)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("File Name", csv_file.name)
        m2.metric("Rows", up_df.shape[0])
        m3.metric("Columns", up_df.shape[1])
        m4.metric("Missing Values", int(up_df.isnull().sum().sum()))
        st.dataframe(up_df.head(), width="stretch")
        with st.expander("📊 Show Column Statistics"):
            st.dataframe(up_df.describe(), width="stretch")
        with st.expander("🔍 Show Full Dataset"):
            st.dataframe(up_df, width="stretch")
    else:
        st.info("ارفع أي ملف CSV (مثل dataset.csv أو student.csv أو titanic.csv) لتحليله.")

    st.divider()
    st.subheader("2 — Upload Multiple Images (Grid)")
    multi_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "bmp"],
        accept_multiple_files=True,
        key="ex07_multi",
    )
    if multi_files:
        st.success(f"✅ {len(multi_files)} images uploaded")
        cols = st.columns(3)
        for i, file in enumerate(multi_files):
            img = Image.open(file)
            with cols[i % 3]:
                st.image(img, caption=file.name, width="stretch")

# =========================================================
# Example 08 / 09: Session State
# =========================================================
with tab8:
    st.subheader("1 — Counter (With Session State)")
    if "counter" not in st.session_state:
        st.session_state.counter = 0

    b1, b2, b3 = st.columns(3)
    if b1.button("➕ Increment", key="cnt_inc"):
        st.session_state.counter += 1
    if b2.button("➖ Decrement", key="cnt_dec"):
        st.session_state.counter -= 1
    if b3.button("🔄 Reset", key="cnt_reset"):
        st.session_state.counter = 0
    st.metric("Current Count", st.session_state.counter)

    st.divider()
    st.subheader("2 — To-Do List")
    if "todo_list" not in st.session_state:
        st.session_state.todo_list = []

    new_task = st.text_input("Enter a new task", key="todo_input")
    if st.button("➕ Add Task", key="todo_add"):
        if new_task.strip():
            st.session_state.todo_list.append(new_task.strip())
            st.rerun()

    for i, task in enumerate(st.session_state.todo_list):
        col_t, col_d = st.columns([5, 1])
        col_t.write(f"{i + 1}. {task}")
        if col_d.button("🗑️", key=f"del_task_{i}"):
            st.session_state.todo_list.pop(i)
            st.rerun()

    if st.session_state.todo_list and st.button("🧹 Clear All Tasks", key="todo_clear"):
        st.session_state.todo_list = []
        st.rerun()

    st.divider()
    st.subheader("3 — Multi-Step Form (Wizard)")
    if "wizard_step" not in st.session_state:
        st.session_state.wizard_step = 1
    if "wizard_data" not in st.session_state:
        st.session_state.wizard_data = {}

    step = st.session_state.wizard_step
    st.progress(step / 3)
    st.write(f"Step {step} of 3")

    if step == 1:
        name = st.text_input("Full Name", value=st.session_state.wizard_data.get("name", ""))
        age = st.number_input("Age", 15, 80, value=int(st.session_state.wizard_data.get("age", 20)))
        if st.button("Next ➡️", key="wiz_n1"):
            if name.strip():
                st.session_state.wizard_data["name"] = name.strip()
                st.session_state.wizard_data["age"] = age
                st.session_state.wizard_step = 2
                st.rerun()
            else:
                st.error("Please enter your name.")
    elif step == 2:
        major = st.selectbox("Major", ["AI", "CS", "Engineering", "Medicine"])
        year = st.radio("Year", ["1st", "2nd", "3rd", "4th"])
        c_back, c_next = st.columns(2)
        if c_back.button("⬅️ Back", key="wiz_b2"):
            st.session_state.wizard_step = 1
            st.rerun()
        if c_next.button("Next ➡️", key="wiz_n2"):
            st.session_state.wizard_data["major"] = major
            st.session_state.wizard_data["year"] = year
            st.session_state.wizard_step = 3
            st.rerun()
    else:
        data = st.session_state.wizard_data
        st.write(f"**Name:** {data.get('name')}")
        st.write(f"**Age:** {data.get('age')}")
        st.write(f"**Major:** {data.get('major')}")
        st.write(f"**Year:** {data.get('year')}")
        c_back, c_sub = st.columns(2)
        if c_back.button("⬅️ Back", key="wiz_b3"):
            st.session_state.wizard_step = 2
            st.rerun()
        if c_sub.button("✅ Submit", key="wiz_sub"):
            st.success("🎉 Registration complete!")
            st.balloons()
            st.session_state.wizard_step = 1
            st.session_state.wizard_data = {}

# =========================================================
# Example 11: Image Display & Operations
# =========================================================
with tab11:
    img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp"], key="ex11_img")
    if img_file is not None:
        image = Image.open(img_file)
        img_array = np.array(image)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Width", f"{image.width}px")
        m2.metric("Height", f"{image.height}px")
        m3.metric("Channels", img_array.shape[2] if len(img_array.shape) == 3 else 1)
        m4.metric("Mode", image.mode)

        display_width = st.slider("Display width (px)", 100, 800, 400, key="ex11_w")
        st.image(image, caption="Uploaded Image", width=display_width)

        operations = {
            "Original": image,
            "Grayscale": ImageOps.grayscale(image),
            "Flip Horizontal": ImageOps.mirror(image),
            "Flip Vertical": ImageOps.flip(image),
            "Rotate 90°": image.rotate(90, expand=True),
            "Blur": image.filter(ImageFilter.GaussianBlur(radius=3)),
            "Edge Detection": image.filter(ImageFilter.FIND_EDGES),
        }

        op_choice = st.selectbox("Choose an operation", list(operations.keys()), key="ex11_op")
        c_orig, c_res = st.columns(2)
        c_orig.image(image, caption="Original", width="stretch")
        c_res.image(operations[op_choice], caption=op_choice, width="stretch")

        with st.expander("🔢 Show Pixel Array & Normalized Preview"):
            st.write(f"Shape: `{img_array.shape}` | dtype: `{img_array.dtype}`")
            normalized = img_array / 255.0
            st.image(normalized, caption="Normalized NumPy array (0.0–1.0)", width=300)

        st.subheader("Image Grid")
        grid_cols = st.columns(3)
        for i, (op_name, op_img) in enumerate(operations.items()):
            with grid_cols[i % 3]:
                st.image(op_img, caption=op_name, width="stretch")
    else:
        st.info("ارفع صورة لاختبار المقاييس، العمليات الست، والمصفوفة المطبّعة.")
