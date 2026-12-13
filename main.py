from pathlib import Path

from src.data_loader import (
    load_dataset,
    print_dataset_summary
)


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR / "data" / "processed_timeseries.csv"
)


def main():

    print("Uncertainty-Aware Energy Management")
    print("-----------------------------------")

    df = load_dataset(DATA_PATH)

    print_dataset_summary(df)

    print("\nFirst 5 energy observations:")

    print(
        df[
            [
                "solar_pv_kw",
                "building_load_kw",
                "tariff_inr_kwh",
            ]
        ].head()
    )


if __name__ == "__main__":
    main()