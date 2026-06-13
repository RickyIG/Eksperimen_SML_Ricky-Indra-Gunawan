import argparse
import logging
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ZERO_AS_NAN = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

IMPUTATION_STRATEGY = {
    "Glucose": "mean",
    "BloodPressure": "mean",
    "BMI": "mean",
    "SkinThickness": "median",
    "Insulin": "median",
}


def load_data(path):
    df = pd.read_csv(path)
    logger.info(f"Berhasil memuat {len(df)} baris dan {df.shape[1]} kolom dari '{path}'")
    return df


def handle_zeros(df):
    df = df.copy()
    for col in ZERO_AS_NAN:
        if col not in df.columns:
            continue
        n_zeros = (df[col] == 0).sum()
        df[col] = df[col].replace(0, np.nan)
        logger.info(
            f"  '{col}': {n_zeros} nilai 0 diubah menjadi NaN "
            f"({n_zeros / len(df) * 100:.1f}%)"
        )
    return df


def drop_duplicates(df):
    n_before = len(df)
    df = df.drop_duplicates()
    removed = n_before - len(df)
    logger.info(f"Menghapus {removed} baris duplikat. Sisa data: {len(df)}")
    return df


def split_data(df, test_size, target_col="Outcome"):
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    logger.info(f"Data train: {len(X_train)} baris | Positive rate: {y_train.mean():.3f}")
    logger.info(f"Data test : {len(X_test)} baris | Positive rate: {y_test.mean():.3f}")
    return X_train, X_test, y_train, y_test


def impute_missing(X_train, X_test):
    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()
    impute_values = {}

    for col, strategy in IMPUTATION_STRATEGY.items():
        if col not in X_train_imputed.columns:
            logger.warning(f"  '{col}' tidak ditemukan, imputation dilewati")
            continue

        train_non_missing = X_train_imputed[col].dropna()
        if strategy == "mean":
            fill_value = train_non_missing.mean()
        elif strategy == "median":
            fill_value = train_non_missing.median()
        else:
            raise ValueError(f"Strategy imputation untuk '{col}' tidak didukung: {strategy}")

        impute_values[col] = fill_value
        X_train_imputed[col] = X_train_imputed[col].fillna(fill_value)
        X_test_imputed[col] = X_test_imputed[col].fillna(fill_value)

        logger.info(
            f"  '{col}': {strategy} = {fill_value:.4f} | "
            f"skew train = {train_non_missing.skew():.3f}"
        )

    train_nan = X_train_imputed.isnull().sum().sum()
    test_nan = X_test_imputed.isnull().sum().sum()
    logger.info(f"Sisa NaN train/test: {train_nan} / {test_nan}")

    return X_train_imputed, X_test_imputed, impute_values


def audit_outliers(
    X_train_reference,
    X_train_imputed,
    X_test_imputed,
):
    iqr_bounds = {}
    feature_cols = X_train_imputed.select_dtypes(include=[np.number]).columns

    for col in feature_cols:
        train_reference = X_train_reference[col].dropna()
        q1 = train_reference.quantile(0.25)
        q3 = train_reference.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_bounds[col] = (lower, upper)

        n_train = ((X_train_imputed[col] < lower) | (X_train_imputed[col] > upper)).sum()
        n_test = ((X_test_imputed[col] < lower) | (X_test_imputed[col] > upper)).sum()

        logger.info(
            f"  '{col}': train={n_train}, test={n_test}, "
            f"batas=[{lower:.3f}, {upper:.3f}] -> dipertahankan"
        )

    return iqr_bounds


def scale_features(X_train, X_test):
    feature_cols = X_train.columns
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_cols,
        index=X_test.index,
    )

    logger.info(f"Menerapkan StandardScaler pada {len(feature_cols)} fitur")
    return X_train_scaled, X_test_scaled, scaler


def save_outputs(
    X_train,
    X_test,
    y_train,
    y_test,
    output_dir,
):
    os.makedirs(output_dir, exist_ok=True)

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    full_df = pd.concat([train_df, test_df], axis=0).sort_index()

    train_path = os.path.join(output_dir, "diabetes_train.csv")
    test_path = os.path.join(output_dir, "diabetes_test.csv")
    full_path = os.path.join(output_dir, "diabetes_processed.csv")

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    full_df.to_csv(full_path, index=False)

    logger.info(f"Train: {len(train_df)} baris -> {train_path}")
    logger.info(f"Test : {len(test_df)} baris -> {test_path}")
    logger.info(f"Total: {len(full_df)} baris -> {full_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline preprocessing otomatis untuk dataset Pima Indians Diabetes"
    )
    parser.add_argument(
        "--input",
        default="../diabetes_raw/diabetes.csv",
        help="Path file CSV mentah (default: ../diabetes_raw/diabetes.csv)",
    )
    parser.add_argument(
        "--output",
        default="diabetes_preprocessing",
        help="Folder output hasil preprocessing",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporsi data test (default: 0.2)",
    )
    args = parser.parse_args()

    logger.info("=== Pipeline Preprocessing Dimulai ===")

    logger.info("Langkah 1: Memuat data")
    df = load_data(args.input)

    logger.info("Langkah 2: Mengganti nilai 0 yang tidak valid menjadi NaN")
    df = handle_zeros(df)

    logger.info("Langkah 3: Menghapus data duplikat")
    df = drop_duplicates(df)

    logger.info("Langkah 4: Train-test split")
    X_train, X_test, y_train, y_test = split_data(
        df, test_size=args.test_size, target_col="Outcome"
    )

    logger.info("Langkah 5: Imputation missing value")
    X_train_imputed, X_test_imputed, _ = impute_missing(X_train, X_test)

    logger.info("Langkah 6: Audit outlier tanpa capping")
    audit_outliers(X_train, X_train_imputed, X_test_imputed)

    logger.info("Langkah 7: Standardisasi fitur")
    X_train_scaled, X_test_scaled, _ = scale_features(X_train_imputed, X_test_imputed)

    logger.info("Langkah 8: Menyimpan hasil preprocessing")
    save_outputs(X_train_scaled, X_test_scaled, y_train, y_test, args.output)

    logger.info("=== Pipeline Preprocessing Selesai ===")


if __name__ == "__main__":
    main()
