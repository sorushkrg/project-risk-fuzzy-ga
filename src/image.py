
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_DIR = Path(
    "/home/sorushkrg/Documents/GitHub/project-risk-fuzzy-ga"
)

# Automatically find the dataset inside this directory
DATASET_DIR = PROJECT_DIR / "data" / "raw"

# All outputs will be saved here
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Variables introduced in the thesis
FEATURES = [
    "loc",
    "v(g)",
    "ev(g)",
    "lOCode",
    "uniq_Op",
    "uniq_Opnd",
    "branchCount",
]

# Possible target column names
TARGET_CANDIDATES = [
    "defects",
    "defect",
    "class",
    "label",
    "is_defective",
]

# Expected class coding
# 0 = Non-defective
# 1 = Defective

CLASS_LABELS = {
    0: "Non-defective",
    1: "Defective",
}


# =========================================================
# 2. FIND DATASET AUTOMATICALLY
# =========================================================

def find_dataset_file():

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist:\n{DATASET_DIR}"
        )

    supported_extensions = {
        ".csv",
        ".xlsx",
        ".xls",
        ".arff",
    }

    files = [
        file
        for file in DATASET_DIR.rglob("*")
        if file.is_file()
        and file.suffix.lower() in supported_extensions
    ]

    # Prefer a file whose name starts with JM1
    jm1_files = [
        file
        for file in files
        if file.stem.lower().startswith("jm1")
    ]

    if len(jm1_files) == 1:
        return jm1_files[0]

    if len(jm1_files) > 1:
        raise RuntimeError(
            "Multiple JM1 files were found:\n"
            + "\n".join(str(file) for file in jm1_files)
            + "\nPlease keep only the intended file or specify its name."
        )

    # If no JM1-named file exists, use the only available dataset
    if len(files) == 1:
        return files[0]

    if not files:
        raise FileNotFoundError(
            f"No CSV, Excel or ARFF dataset found in:\n{DATASET_DIR}"
        )

    raise RuntimeError(
        "Multiple dataset files found, but no JM1 filename was identified:\n"
        + "\n".join(str(file) for file in files)
    )


# =========================================================
# 3. LOAD DATASET
# =========================================================

def load_dataset(file_path):

    extension = file_path.suffix.lower()

    if extension == ".csv":

        try:
            df = pd.read_csv(
                file_path,
                sep=None,
                engine="python",
                encoding="utf-8-sig",
            )

        except UnicodeDecodeError:

            df = pd.read_csv(
                file_path,
                sep=None,
                engine="python",
                encoding="latin1",
            )

    elif extension in [".xlsx", ".xls"]:

        df = pd.read_excel(file_path)

    elif extension == ".arff":

        from scipy.io import arff

        data, metadata = arff.loadarff(
            str(file_path)
        )

        df = pd.DataFrame(data)

        # Decode ARFF byte strings
        for column in df.select_dtypes(
            include="object"
        ).columns:

            df[column] = df[column].apply(
                lambda value: (
                    value.decode("utf-8")
                    if isinstance(value, bytes)
                    else value
                )
            )

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    return df


# =========================================================
# 4. COLUMN MATCHING
# =========================================================

def normalize_name(name):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower()
    )


def find_column(df, candidates):

    normalized_columns = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in normalized_columns:
            return normalized_columns[key]

    return None


# =========================================================
# 5. TARGET LABEL CONVERSION
# =========================================================

def convert_target(value):
    """
    Convert target labels to:

    0 = Non-defective
    1 = Defective

    Assumed mapping:
    True  -> 1
    False -> 0
    """

    if pd.isna(value):
        return np.nan

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    if isinstance(value, (bool, np.bool_)):
        return int(value)

    text = str(value).strip().lower()

    mapping = {
        "true": 1,
        "false": 0,
        "yes": 1,
        "no": 0,
        "defective": 1,
        "non-defective": 0,
        "nondefective": 0,
        "buggy": 1,
        "clean": 0,
        "positive": 1,
        "negative": 0,
    }

    if text in mapping:
        return mapping[text]

    try:

        number = float(text)

        if number in [0, 1]:
            return int(number)

    except ValueError:
        pass

    raise ValueError(
        f"Unknown target label: {value!r}. "
        "Please check the original class labels."
    )


# =========================================================
# 6. PREPARE DATASET
# =========================================================

def prepare_data(df):

    print("\nOriginal columns:")
    print(df.columns.tolist())

    # Find target
    target_column = find_column(
        df,
        TARGET_CANDIDATES
    )

    if target_column is None:

        raise ValueError(
            "Target column was not found. "
            "Expected a column such as 'defects'."
        )

    print("\nTarget column:", target_column)

    # Find requested features
    selected_features = []
    missing_features = []

    for feature in FEATURES:

        actual_column = find_column(
            df,
            [feature]
        )

        if actual_column is not None:
            selected_features.append(actual_column)
        else:
            missing_features.append(feature)

    if missing_features:

        print("\nWARNING: Missing features:")
        print(missing_features)

    if not selected_features:

        raise ValueError(
            "None of the requested features were found."
        )

    print("\nFeatures used in analysis:")
    print(selected_features)

    # Convert target labels
    df["__class__"] = df[target_column].apply(
        convert_target
    )

    # Remove records without valid target
    df = df.dropna(
        subset=["__class__"]
    ).copy()

    df["__class__"] = df["__class__"].astype(int)

    # Validate binary classes
    unique_classes = set(
        df["__class__"].unique()
    )

    if not unique_classes.issubset({0, 1}):

        raise ValueError(
            f"Unexpected target values: {unique_classes}"
        )

    # Convert feature columns to numeric
    for feature in selected_features:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="coerce"
        )

        df[feature] = df[feature].replace(
            [np.inf, -np.inf],
            np.nan
        )

    return df, selected_features


# =========================================================
# 7. CLASS DISTRIBUTION
# BAR CHART + PIE CHART IN ONE IMAGE
# =========================================================

def plot_class_distribution(df):

    counts = (
        df["__class__"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    labels = [
        "Non-defective (0)",
        "Defective (1)"
    ]

    values = counts.values

    if values.sum() == 0:
        raise ValueError("No valid class samples found.")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5.5)
    )

    # -----------------------------------------
    # BAR CHART: NUMBER OF MODULES
    # -----------------------------------------

    bars = axes[0].bar(
        labels,
        values
    )

    axes[0].set_title(
        "Number of Software Modules",
        fontsize=14
    )

    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Number of Modules")

    axes[0].grid(
        axis="y",
        alpha=0.25
    )

    axes[0].tick_params(
        axis="x",
        rotation=10
    )

    for bar, value in zip(bars, values):

        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=11
        )

    # -----------------------------------------
    # PIE CHART: CLASS PERCENTAGES
    # -----------------------------------------

    axes[1].pie(
        values,
        labels=labels,
        autopct="%1.2f%%",
        startangle=90,
        counterclock=False,
        textprops={"fontsize": 11}
    )

    axes[1].set_title(
        "Class Distribution (%)",
        fontsize=14
    )

    axes[1].axis("equal")

    # -----------------------------------------
    # SAVE BOTH CHARTS IN ONE IMAGE
    # -----------------------------------------

    fig.suptitle(
        "JM1 Dataset - Class Distribution",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "01_class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)

    # Save class distribution table
    class_table = pd.DataFrame({
        "Class": labels,
        "Count": values,
        "Percentage": values / values.sum() * 100
    })

    class_table.to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    print("\nClass Distribution:")
    print(class_table.to_string(index=False))


# =========================================================
# 8. FEATURE HISTOGRAMS
# DISTRIBUTION OF FEATURES BY CLASS
# =========================================================

def plot_feature_histograms(df, features):

    columns = 2
    rows = math.ceil(len(features) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, 4 * rows)
    )

    axes = np.array(axes).reshape(-1)

    for index, feature in enumerate(features):

        ax = axes[index]

        class_0 = df.loc[
            df["__class__"] == 0,
            feature
        ].dropna()

        class_1 = df.loc[
            df["__class__"] == 1,
            feature
        ].dropna()

        combined = pd.concat([
            class_0,
            class_1
        ])

        if combined.empty:
            ax.set_visible(False)
            continue

        bins = np.histogram_bin_edges(
            combined,
            bins=30
        )

        if not class_0.empty:

            ax.hist(
                class_0,
                bins=bins,
                density=True,
                alpha=0.6,
                label="Non-defective"
            )

        if not class_1.empty:

            ax.hist(
                class_1,
                bins=bins,
                density=True,
                alpha=0.6,
                label="Defective"
            )

        ax.set_title(
            f"Distribution of {feature}"
        )

        ax.set_xlabel(feature)
        ax.set_ylabel("Density")

        ax.legend()
        ax.grid(alpha=0.2)

    # Hide unused subplots
    for index in range(len(features), len(axes)):
        axes[index].set_visible(False)

    fig.suptitle(
        "JM1 - Feature Distributions by Class",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "02_feature_histograms.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# =========================================================
# 9. FEATURE BOXPLOTS
# COMPARE TWO CLASSES
# =========================================================

def plot_feature_boxplots(df, features):

    columns = 2
    rows = math.ceil(len(features) / columns)

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(14, 4 * rows)
    )

    axes = np.array(axes).reshape(-1)

    for index, feature in enumerate(features):

        ax = axes[index]

        class_0 = df.loc[
            df["__class__"] == 0,
            feature
        ].dropna()

        class_1 = df.loc[
            df["__class__"] == 1,
            feature
        ].dropna()

        data = [
            class_0,
            class_1
        ]

        if not any(len(values) for values in data):
            ax.set_visible(False)
            continue

        ax.boxplot(
            data,
            showfliers=False
        )

        ax.set_xticks([1, 2])

        ax.set_xticklabels([
            "Non-defective",
            "Defective"
        ])

        ax.set_title(
            f"Boxplot of {feature}"
        )

        ax.set_ylabel(feature)
        ax.grid(axis="y", alpha=0.2)

    # Hide unused subplots
    for index in range(len(features), len(axes)):
        axes[index].set_visible(False)

    fig.suptitle(
        "JM1 - Feature Spread by Class",
        fontsize=16
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "03_feature_boxplots.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close(fig)


# =========================================================
# 10. DESCRIPTIVE STATISTICS
# =========================================================

def create_statistics_table(df, features):

    records = []

    for class_value, class_name in CLASS_LABELS.items():

        class_df = df[
            df["__class__"] == class_value
        ]

        for feature in features:

            series = class_df[feature].dropna()

            if series.empty:
                continue

            records.append({

                "Class": class_name,

                "Feature": feature,

                "Count": series.count(),

                "Mean": series.mean(),

                "Standard Deviation": series.std(),

                "Median": series.median(),

                "Minimum": series.min(),

                "Maximum": series.max(),

            })

    statistics_df = pd.DataFrame(records)

    # Save CSV
    statistics_df.to_csv(
        OUTPUT_DIR / "04_feature_statistics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Save Excel
    statistics_df.to_excel(
        OUTPUT_DIR / "04_feature_statistics.xlsx",
        index=False
    )

    print("\nDescriptive Statistics:")
    print(statistics_df.to_string(index=False))

    return statistics_df


# =========================================================
# 11. MAIN
# =========================================================

def main():

    print("=" * 65)
    print("JM1 DATASET ANALYSIS AND VISUALIZATION")
    print("=" * 65)

    # Automatically locate dataset
    dataset_path = find_dataset_file()

    print("\nSelected dataset:")
    print(dataset_path)

    # Load data
    print("\nLoading dataset...")

    df = load_dataset(dataset_path)

    print("\nOriginal dataset shape:")
    print(df.shape)

    # Prepare data
    df, selected_features = prepare_data(df)

    print("\nDataset shape after target cleaning:")
    print(df.shape)

    print("\nSelected features:")
    print(selected_features)

    # 1. Class distribution:
    # One image with bar chart and pie chart
    print("\n[1/4] Creating class distribution charts...")

    plot_class_distribution(df)

    # 2. Feature histograms
    print("\n[2/4] Creating feature histograms...")

    plot_feature_histograms(
        df,
        selected_features
    )

    # 3. Feature boxplots
    print("\n[3/4] Creating feature boxplots...")

    plot_feature_boxplots(
        df,
        selected_features
    )

    # 4. Descriptive statistics
    print("\n[4/4] Creating descriptive statistics...")

    create_statistics_table(
        df,
        selected_features
    )

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nResults saved in:")
    print(OUTPUT_DIR)


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":
    main()
