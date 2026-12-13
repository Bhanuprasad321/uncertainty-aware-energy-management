from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "processed_timeseries.csv"


def main():
    df = pd.read_csv(DATA_PATH)

    print("Energy Management System")
    print("------------------------")

    print("Dataset loaded successfully!")
    print("Total rows:", df.shape[0])
    print("Total columns:", df.shape[1])
    print("Missing values:", df.isnull().sum().sum())

    print("\nColumn names:")
    print(df.columns.tolist())


if __name__ == "__main__":
    main()