import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')


class Tee:
    """کلاسی برای نوشتن هم‌زمان خروجی روی ترمینال و داخل فایل متنی"""

    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# =========================================================
# VISUALIZATION HELPERS
# =========================================================

def save_class_distribution_chart(
    y_train_before, y_train_after,
    y_test_before, y_test_after,
    figures_dir, timestamp,
):
    """
    نمودار توزیع کلاس قبل و بعد از SMOTE
    برای هر دو مجموعه Train و Test
    """

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        'Class Distribution Before and After SMOTE',
        fontsize=14, fontweight='bold', y=1.02,
    )

    colors = ['#4C72B0', '#DD8452']
    labels = ['Non-Defective (0)', 'Defective (1)']

    for ax, (title, before, after) in zip(
        axes,
        [
            ('Training Set', y_train_before, y_train_after),
            ('Test Set', y_test_before, y_test_after),
        ],
    ):
        counts_before = [
            (before == 0).sum(),
            (before == 1).sum(),
        ]
        counts_after = [
            (pd.Series(after) == 0).sum(),
            (pd.Series(after) == 1).sum(),
        ]

        x = np.arange(2)
        width = 0.35

        bars1 = ax.bar(
            x - width / 2, counts_before, width,
            label='Before SMOTE', color=colors[0], alpha=0.85,
        )
        bars2 = ax.bar(
            x + width / 2, counts_after, width,
            label='After SMOTE', color=colors[1], alpha=0.85,
        )

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel('Number of Samples')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)

        for bar in bars1:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                str(int(bar.get_height())),
                ha='center', va='bottom', fontsize=9,
            )
        for bar in bars2:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 30,
                str(int(bar.get_height())),
                ha='center', va='bottom', fontsize=9,
            )

    plt.tight_layout()

    path = os.path.join(
        figures_dir,
        f'phase1_class_distribution_{timestamp}.png',
    )
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

    return path


def save_correlation_heatmap(X_clean, figures_dir, timestamp):
    """
    Correlation Heatmap برای همه featureها (قبل از feature selection)
    """

    corr_matrix = X_clean.corr()

    n_features = len(corr_matrix.columns)
    fig_size = max(12, n_features * 0.7)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt='.2f',
        cmap='coolwarm',
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
        annot_kws={'size': 7},
        mask=False,
    )

    ax.set_title(
        'Feature Correlation Matrix (All Features — Before Feature Selection)',
        fontsize=13, fontweight='bold', pad=15,
    )

    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    path = os.path.join(
        figures_dir,
        f'phase1_correlation_heatmap_{timestamp}.png',
    )
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

    return path


# =========================================================
# MAIN
# =========================================================

def analyze_dataset_changes():
    # ---------------------------------------------------------
    # 0. SETUP REPORT & OUTPUT DIRECTORIES
    # ---------------------------------------------------------
    report_dir = "../report"
    processed_dir = "../data/processed"
    figures_dir = os.path.join(report_dir, "figures", "phase1")

    os.makedirs(report_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report_path = os.path.join(report_dir, f"preprocessing_report_{timestamp}.txt")

    tee = Tee(report_path)
    original_stdout = sys.stdout
    sys.stdout = tee

    try:
        input_path = "../data/raw/jm1.csv"

        # ---------------------------------------------------------
        # 1. BEFORE PREPROCESSING (Raw Data)
        # ---------------------------------------------------------
        print("=" * 60)
        print("--- BEFORE PREPROCESSING (RAW DATA) ---")
        print("=" * 60)

        df_raw = pd.read_csv(input_path, na_values='?')

        total_rows_raw = len(df_raw)
        total_cols_raw = len(df_raw.columns)

        print(f"Total Rows (Instances): {total_rows_raw}")
        print(f"Total Columns (Features + Target): {total_cols_raw}")

        print("\nClass Distribution (Raw):")
        print(df_raw['defects'].value_counts().to_string())

        # ---------------------------------------------------------
        # 2. APPLYING 5-STEP AUTOMATIC DATA CLEANING
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- EXECUTION OF 5 CLEANING STEPS ---")
        print("=" * 60)

        df_clean = df_raw.copy()

        # STEP 1 & 3: Handling Missing & Invalid Values
        missing_before = df_clean.isna().sum().sum()
        df_clean.dropna(inplace=True)
        missing_after = df_clean.isna().sum().sum()
        print(f"[STEP 1 & 3] Missing/Invalid values before: {missing_before}, after: {missing_after}")
        print(f"             Rows dropped: {missing_before - missing_after}")

        # STEP 2: Removing Duplicate Data
        duplicates_count = df_clean.duplicated().sum()
        df_clean.drop_duplicates(inplace=True)
        print(f"[STEP 2] Duplicate rows removed: {duplicates_count}")

        # STEP 4: Handling Inconsistent Data
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        feature_numeric_cols = [col for col in numeric_cols if col != 'defects']
        inconsistent_mask = (df_clean[feature_numeric_cols] < 0).any(axis=1)
        inconsistent_count = inconsistent_mask.sum()
        df_clean = df_clean[~inconsistent_mask]
        print(f"[STEP 4] Inconsistent rows removed (Negative values check): {inconsistent_count}")

        # STEP 5: Handling Outliers (Winsorization at 1st & 99th percentiles)
        feature_cols = [col for col in df_clean.columns if col != 'defects']
        print(f"[STEP 5] Outlier handling will be applied on training data only.")

        df_clean.reset_index(drop=True, inplace=True)

        # ---------------------------------------------------------
        # 3. TRAIN-TEST SPLIT (BEFORE SCALING/BALANCING)
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- TRAIN-TEST SPLIT (BEFORE SCALING/BALANCING) ---")
        print("=" * 60)

        X = df_clean.drop('defects', axis=1)
        y = df_clean['defects'].astype(int)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_train = X_train_raw.copy()
        X_test = X_test_raw.copy()

        print(f"Training set size: {len(X_train)} ({len(X_train) / len(X) * 100:.1f}%)")
        print(f"Testing set size: {len(X_test)} ({len(X_test) / len(X) * 100:.1f}%)")
        print(f"\nClass distribution in TRAIN (before SMOTE):")
        print(y_train.value_counts().to_string())
        print(f"\nClass distribution in TEST (before SMOTE):")
        print(y_test.value_counts().to_string())

        # ---------------------------------------------------------
        # 4. WINSORIZATION (ON TRAINING DATA ONLY)
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- OUTLIER HANDLING (ON TRAINING DATA ONLY) ---")
        print("=" * 60)

        for col in feature_cols:
            lower_bound = X_train[col].quantile(0.01)
            upper_bound = X_train[col].quantile(0.99)
            X_train[col] = np.clip(X_train[col], lower_bound, upper_bound)
            X_test[col] = np.clip(X_test[col], lower_bound, upper_bound)

        print(f"Outliers capped on {len(feature_cols)} feature columns (using train percentiles).")

        # ---------------------------------------------------------
        # 5. NORMALIZATION (FIT ON TRAINING DATA ONLY)
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- NORMALIZATION (ON TRAINING DATA) ---")
        print("=" * 60)

        scaler = MinMaxScaler()

        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns
        )

        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns
        )

        print("Scaler fitted on TRAINING data only.")
        print("TRAINING data normalization (min/max):")
        print(f"  Min: {X_train_scaled.min().min():.4f}, Max: {X_train_scaled.max().max():.4f}")
        print("TEST data normalization (min/max, using train parameters):")
        print(f"  Min: {X_test_scaled.min().min():.4f}, Max: {X_test_scaled.max().max():.4f}")

        # ---------------------------------------------------------
        # 6. BALANCING (SMOTE ON BOTH TRAIN AND TEST DATA)
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- SMOTE BALANCING (ON BOTH TRAIN AND TEST DATA) ---")
        print("=" * 60)

        smote_train = SMOTE(random_state=42, sampling_strategy=0.8)
        X_train_balanced, y_train_balanced = smote_train.fit_resample(X_train_scaled, y_train)

        print(f"SMOTE applied to TRAINING set.")
        print(f"\nClass distribution in TRAIN (before SMOTE):")
        print(y_train.value_counts().to_string())
        print(f"\nClass distribution in TRAIN (after SMOTE):")
        print(pd.Series(y_train_balanced).value_counts().to_string())

        smote_test = SMOTE(random_state=42, sampling_strategy=0.8)
        X_test_balanced, y_test_balanced = smote_test.fit_resample(X_test_scaled, y_test)

        print(f"\nSMOTE applied to TEST set.")
        print(f"\nClass distribution in TEST (before SMOTE):")
        print(y_test.value_counts().to_string())
        print(f"\nClass distribution in TEST (after SMOTE):")
        print(pd.Series(y_test_balanced).value_counts().to_string())

        # ---------------------------------------------------------
        # 7. SUMMARY & SAVING
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- SUMMARY OF CHANGES ---")
        print("=" * 60)

        print(f"Raw dataset: {total_rows_raw} rows")
        print(f"After cleaning: {len(X)} rows")
        print(f"Train set (before SMOTE): {len(X_train)} rows")
        print(f"Train set (after SMOTE): {len(X_train_balanced)} rows")
        print(f"Test set (before SMOTE): {len(X_test)} rows")
        print(f"Test set (after SMOTE): {len(X_test_balanced)} rows")
        print(f"Total rows saved: {len(X_train_balanced) + len(X_test_balanced)} rows")

        X_train_balanced.to_csv(os.path.join(processed_dir, "X_train.csv"), index=False)
        pd.DataFrame(y_train_balanced, columns=['defects']).to_csv(
            os.path.join(processed_dir, "y_train.csv"), index=False
        )

        X_test_balanced.to_csv(os.path.join(processed_dir, "X_test.csv"), index=False)
        pd.DataFrame(y_test_balanced, columns=['defects']).to_csv(
            os.path.join(processed_dir, "y_test.csv"), index=False
        )

        print("\n" + "=" * 60)
        print("--- FILES SAVED ---")
        print("=" * 60)
        print("X_train.csv (balanced with SMOTE)")
        print("y_train.csv (balanced with SMOTE)")
        print("X_test.csv (balanced with SMOTE)")
        print("y_test.csv (balanced with SMOTE)")

        # ---------------------------------------------------------
        # 8. VISUALIZATIONS
        # ---------------------------------------------------------
        print("\n" + "=" * 60)
        print("--- GENERATING FIGURES ---")
        print("=" * 60)

        # نمودار ۱: توزیع کلاس قبل و بعد SMOTE
        path_dist = save_class_distribution_chart(
            y_train, y_train_balanced,
            y_test, y_test_balanced,
            figures_dir, timestamp,
        )
        print(f"✓ Class Distribution Chart: {path_dist}")

        # نمودار ۲: Correlation Heatmap (همه featureها)
        path_corr = save_correlation_heatmap(
            X_train_scaled,
            figures_dir, timestamp,
        )
        print(f"✓ Correlation Heatmap:      {path_corr}")

        print(f"\n[INFO] Figures saved to: {figures_dir}")
        print(f"[INFO] Report saved to:   {report_path}")

    finally:
        sys.stdout = original_stdout
        tee.close()


if __name__ == "__main__":
    analyze_dataset_changes()