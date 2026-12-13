import unittest
from pathlib import Path

import pandas as pd

from src.data_loader import (
    load_dataset,
    validate_dataset
)


DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "processed_timeseries.csv"
)


class TestDataLoader(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_dataset(DATA_PATH).reset_index()

    def test_valid_dataset(self):
        self.assertTrue(validate_dataset(self.df.copy()))

    def test_negative_solar_power(self):
        df = self.df.copy()
        df.loc[0, "solar_pv_kw"] = -5

        with self.assertRaisesRegex(ValueError, "Negative"):
            validate_dataset(df)

    def test_missing_value(self):
        df = self.df.copy()
        df.loc[0, "building_load_kw"] = float("nan")

        with self.assertRaisesRegex(ValueError, "Missing"):
            validate_dataset(df)

    def test_duplicate_timestamp(self):
        df = self.df.copy()
        df.loc[1, "timestamp"] = df.loc[0, "timestamp"]

        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_dataset(df)

    def test_missing_hour(self):
        df = self.df.copy()
        df = df.drop(index=1)

        with self.assertRaisesRegex(ValueError, "hourly"):
            validate_dataset(df)


if __name__ == "__main__":
    unittest.main()