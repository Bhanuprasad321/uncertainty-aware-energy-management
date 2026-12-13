from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = [
    "timestamp",
    "solar_pv_kw",
    "building_load_kw",
    "ghi_wm2",
    "temp_air_c",
    "wind_speed_ms",
    "tariff_inr_kwh",
]


def load_dataset(file_path):
    file_path = Path(file_path)

    # Check whether the file exists
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Read CSV
    df = pd.read_csv(file_path)

    # Rename timestamp column
    if "Unnamed: 0" in df.columns:
        df = df.rename(
            columns={"Unnamed: 0": "timestamp"}
        )

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert timestamp to datetime
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="raise"
    )

    # Sort observations chronologically
    df = df.sort_values("timestamp")
    df = df.reset_index(drop=True)

    # Validate dataset
    validate_dataset(df)

    # Set timestamp as index
    df = df.set_index("timestamp")

    return df


def validate_dataset(df):

    # 1. Check sufficient observations
    if len(df) < 2:
        raise ValueError(
            "Dataset must contain at least two observations."
        )

    # 2. Check missing values
    missing_values = df.isnull().sum()

    if missing_values.sum() > 0:
        raise ValueError(
            f"Missing values found:\n"
            f"{missing_values[missing_values > 0]}"
        )

    # 3. Check duplicate timestamps
    if df["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps found.")

    # 4. Check continuous hourly intervals
    time_differences = df["timestamp"].diff().dropna()

    if not (time_differences == pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Dataset does not contain continuous hourly data."
        )

    # 5. Check numerical data
    numerical_data = df.drop(columns=["timestamp"])

    for column in numerical_data.columns:
        if not pd.api.types.is_numeric_dtype(
            numerical_data[column]
        ):
            raise ValueError(
                f"Non-numeric values in column: {column}"
            )

    if not np.isfinite(numerical_data.to_numpy()).all():
        raise ValueError("Non-finite numerical values found.")

    # 6. Check physically invalid negative values
    non_negative_columns = [
        "solar_pv_kw",
        "building_load_kw",
        "ghi_wm2",
        "wind_speed_ms",
        "tariff_inr_kwh",
    ]

    for column in non_negative_columns:
        if (df[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}"
            )

    print("Dataset validation successful!")

    return True

def print_dataset_summary(df):

    interval_hours = (
        df.index[1] - df.index[0]
    ).total_seconds() / 3600

    print("\n" + "=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    print(f"Total observations : {len(df)}")
    print(f"Data columns       : {len(df.columns)}")
    print(f"Start date         : {df.index.min()}")
    print(f"End date           : {df.index.max()}")
    print(f"Interval           : {interval_hours} hour(s)")
    print(f"Missing values     : {df.isnull().sum().sum()}")

    print("\nSOLAR GENERATION")

    print(
        f"Maximum power : "
        f"{df['solar_pv_kw'].max():.2f} kW"
    )

    print(
        f"Average power : "
        f"{df['solar_pv_kw'].mean():.2f} kW"
    )

    print(
        f"Total energy  : "
        f"{df['solar_pv_kw'].sum() * interval_hours:.2f} kWh"
    )

    print("\nBUILDING CONSUMPTION")

    print(
        f"Maximum power : "
        f"{df['building_load_kw'].max():.2f} kW"
    )

    print(
        f"Average power : "
        f"{df['building_load_kw'].mean():.2f} kW"
    )

    print(
        f"Total energy  : "
        f"{df['building_load_kw'].sum() * interval_hours:.2f} kWh"
    )

    print("\nELECTRICITY TARIFF")

    print(
        f"Minimum tariff : "
        f"INR {df['tariff_inr_kwh'].min():.2f}/kWh"
    )

    print(
        f"Maximum tariff : "
        f"INR {df['tariff_inr_kwh'].max():.2f}/kWh"
    )

    print("=" * 50)