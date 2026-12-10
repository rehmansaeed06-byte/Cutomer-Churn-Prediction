import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

client = pd.read_csv("Client.csv")
record = pd.read_csv("Record.csv")

df = record.merge(
    client,
    on="Customer_ID",
    how="inner",
    validate="one_to_one"
)

print("Dataset loaded successfully!")
print("Total customers:", len(df))
print("Total columns:", len(df.columns))

charts_folder = Path("charts")
charts_folder.mkdir(exist_ok=True)

BACKGROUND = "#232136"
PINK = "#EB6F92"
SALMON = "#EA9A97"
TEXT_COLOR = "#D8D5E5"
GRID_COLOR = "#45415F"

STATUS_COLORS = {
    "Stayed": PINK,
    "Churned": SALMON
}

sns.set_theme(style="darkgrid")

plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "axes.edgecolor": GRID_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.titlecolor": TEXT_COLOR,
    "xtick.color": TEXT_COLOR,
    "ytick.color": TEXT_COLOR,
    "grid.color": GRID_COLOR,
    "text.color": TEXT_COLOR,
    "font.family": "DejaVu Sans"
})


def style_axis(ax):
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=TEXT_COLOR)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.8)

    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def save_chart(fig, filename):
    filepath = charts_folder / filename
    fig.tight_layout()

    fig.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight",
        facecolor=BACKGROUND,
        edgecolor=BACKGROUND
    )

    print("Saved:", filepath)
    plt.show()
    plt.close(fig)


churn_counts = df["churn"].value_counts().reindex(
    [0, 1],
    fill_value=0
)

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    ["Stayed", "Churned"],
    churn_counts.values,
    color=[PINK, SALMON],
    width=0.6
)

ax.set_title("Customer Churn Distribution", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Customer Status")
ax.set_ylabel("Number of Customers")

for bar in bars:
    height = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{int(height):,}",
        ha="center",
        va="bottom",
        color=TEXT_COLOR,
        fontsize=11
    )

style_axis(ax)
save_chart(fig, "churn.png")


usage_data = df[["churn", "mou_Mean"]].dropna().copy()
usage_data["Customer Status"] = usage_data["churn"].map({
    0: "Stayed",
    1: "Churned"
})

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=usage_data,
    x="Customer Status",
    y="mou_Mean",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=ax
)

ax.set_title("Monthly Usage Comparison", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Customer Status")
ax.set_ylabel("Average Monthly Usage")

style_axis(ax)
save_chart(fig, "usage.png")


billing_data = df[["churn", "rev_Mean"]].dropna().copy()
billing_data["Customer Status"] = billing_data["churn"].map({
    0: "Stayed",
    1: "Churned"
})

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=billing_data,
    x="Customer Status",
    y="rev_Mean",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=ax
)

ax.set_title("Monthly Revenue Comparison", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Customer Status")
ax.set_ylabel("Average Monthly Revenue")

style_axis(ax)
save_chart(fig, "billing.png")


handset_data = df[["churn", "hnd_price"]].dropna().copy()
handset_data["Customer Status"] = handset_data["churn"].map({
    0: "Stayed",
    1: "Churned"
})

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=handset_data,
    x="Customer Status",
    y="hnd_price",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=ax
)

ax.set_title("Handset Price Comparison", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Customer Status")
ax.set_ylabel("Handset Price")

style_axis(ax)
save_chart(fig, "handset.png")


tenure_data = df[["churn", "months"]].dropna().copy()
tenure_data["Customer Status"] = tenure_data["churn"].map({
    0: "Stayed",
    1: "Churned"
})

fig, ax = plt.subplots(figsize=(8, 5))

sns.boxplot(
    data=tenure_data,
    x="Customer Status",
    y="months",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=ax
)

ax.set_title("Customer Tenure Comparison", fontsize=16, fontweight="bold", pad=15)
ax.set_xlabel("Customer Status")
ax.set_ylabel("Months with Company")

style_axis(ax)
save_chart(fig, "tenure.png")


care_data = df[
    ["churn", "custcare_Mean", "drop_vce_Mean"]
].dropna().copy()

care_data["Customer Status"] = care_data["churn"].map({
    0: "Stayed",
    1: "Churned"
})

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.boxplot(
    data=care_data,
    x="Customer Status",
    y="custcare_Mean",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=axes[0]
)

axes[0].set_title("Customer Care Calls", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Customer Status")
axes[0].set_ylabel("Average Customer Care Calls")

style_axis(axes[0])

sns.boxplot(
    data=care_data,
    x="Customer Status",
    y="drop_vce_Mean",
    hue="Customer Status",
    palette=STATUS_COLORS,
    legend=False,
    ax=axes[1]
)

axes[1].set_title("Dropped Voice Calls", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Customer Status")
axes[1].set_ylabel("Average Dropped Calls")

style_axis(axes[1])

fig.suptitle(
    "Customer Service and Call Quality Comparison",
    fontsize=16,
    fontweight="bold",
    color=TEXT_COLOR
)

save_chart(fig, "customer_care.png")

print("\nSix charts generated")


print("\n===== DATA PREPROCESSING CHECK =====")

print("\nDataset shape:")
print(df.shape)

print("\nMissing values:")
missing_values = df.isnull().sum()
missing_values = missing_values[missing_values > 0].sort_values(
    ascending=False
)
print(missing_values)

print("\nTotal missing cells:")
print(df.isnull().sum().sum())

print("\nDuplicate customer IDs:")
print(df["Customer_ID"].duplicated().sum())

print("\nChurn distribution:")
print(df["churn"].value_counts())

print("\nData types:")
print(df.dtypes.value_counts())


print("\n===== MISSING VALUE PERCENTAGES =====")

missing_percentage = (
    df.isnull().mean() * 100
).sort_values(ascending=False)

print(missing_percentage[missing_percentage > 0].round(2))

print("\n===== CATEGORICAL COLUMN INFORMATION =====")

catego_columns = df.select_dtypes(
    include=["object", "string", "category"]
).columns

for column in catego_columns:
    print(f"\n{column}")
    print("Unique values:", df[column].nunique())
    print(df[column].value_counts(dropna=False).head(10))

print("\n===== TARGET COLUMN CHECK =====")

print(df["churn"].value_counts(normalize=True).mul(100).round(2))


X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]

numeric_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X.select_dtypes(
    include=["object", "string", "category"]
).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="constant",
        fill_value="Missing"
    )),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n===== FEATURE PREPARATION =====")

print("Numerical features:", len(numeric_columns))
print("Categorical features:", len(categorical_columns))

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining churn distribution:")
print(y_train.value_counts())

print("\nTesting churn distribution:")
print(y_test.value_counts())

print("\nPreprocessing pipeline created")

logistic_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_model.fit(X_train, y_train)

y_pred = logistic_model.predict(X_test)

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

random_forest_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

random_forest_model.fit(X_train, y_train)

rf_pred = random_forest_model.predict(X_test)

print("\n===== RANDOM FOREST =====")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall:", recall_score(y_test, rf_pred))
print("F1 Score:", f1_score(y_test, rf_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

feature_names = random_forest_model.named_steps["preprocessor"].get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": random_forest_model.named_steps["classifier"].feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\n===== TOP 15 IMPORTANT FEATURES =====")
print(importance_df.head(15).to_string(index=False))

top_features = importance_df.head(15).sort_values(
    by="Importance", ascending=True
)

fig, ax = plt.subplots(figsize=(10, 7))

fig.patch.set_facecolor(BACKGROUND)
ax.set_facecolor(BACKGROUND)

ax.barh(
    top_features["Feature"],
    top_features["Importance"],
    color=PINK
)

ax.set_title("Top 15 Factors Influencing Churn Predictions", color="#D8D5E5")
ax.set_xlabel("Feature Importance", color="#D8D5E5")
ax.tick_params(color="#D8D5E5")
ax.grid(axis="x", color="#45415F", alpha=0.5)

for spine in ax.spines.values():
    spine.set_color="#45415F"

plt.tight_layout()
plt.savefig(charts_folder / "feature_importance.png", dpi=300, facecolor=BACKGROUND)
plt.show()
plt.close(fig)
print("\n===== HANDSET AGE BY CUSTOMER STATUS =====")

print(
    df.groupby("churn")["eqpdays"]
    .agg(["mean", "median"])
    .rename(index={0: "Stayed", 1: "Churned"})
)
print("\n===== CUSTOMER TENURE BY CUSTOMER STATUS =====")

print(
    df.groupby("churn")["months"]
    .agg(["mean", "median"])
    .rename(index={0: "Stayed", 1: "Churned"})
)
print("\n===== MONTHLY USAGE CHANGE BY CUSTOMER STATUS =====")

print(
    df.groupby("churn")["change_mou"]
    .agg(["mean", "median"])
    .rename(index={0: "Stayed", 1: "Churned"})
)