
import sys
import sqlite3
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "Python Scripts"))

from availability_rules import (
    normalise_listing_id,
    available_source_listing_ids,
    filter_available_listings,
)


class AvailabilityRulesTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test_home_match.db"

        database = sqlite3.connect(self.database_path)

        try:
            database.execute("""
                CREATE TABLE accommodation (
                    property_id INTEGER PRIMARY KEY,
                    source_listing_id INTEGER,
                    availability_status TEXT
                )
            """)

            database.executemany("""
                INSERT INTO accommodation
                (property_id, source_listing_id, availability_status)
                VALUES (?, ?, ?)
            """, [
                (1, 101, "available"),
                (2, 102, "unavailable"),
                (3, 103, "available"),
                (4, 104, "unknown"),
                (5, None, "available"),
                (6, 106, "available"),
            ])

            database.commit()

        finally:
            database.close()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_normalise_valid_integer_ids(self):
        values = [101, "102", 103.0, "104.0", "00105"]
        expected = [101, 102, 103, 104, 105]

        actual = [normalise_listing_id(value) for value in values]

        self.assertEqual(actual, expected)

    def test_normalise_invalid_ids_returns_none(self):
        values = [
            None, "", "invalid", "101.5", 101.5,
            -1, float("nan"), float("inf"),
            9223372036854775808,
        ]

        for value in values:
            with self.subTest(value=value):
                self.assertIsNone(normalise_listing_id(value))

    def test_available_source_listing_ids(self):
        result = available_source_listing_ids(self.database_path)
        self.assertEqual(result, {101, 103, 106})

    def test_filter_available_listings(self):
        listings = pd.DataFrame({
            "id": [101, 102, 103, 104, 105, 106],
            "name": ["A", "B", "C", "D", "E", "F"],
        })

        result = filter_available_listings(
            listings, self.database_path
        )

        self.assertEqual(result["id"].tolist(), [101, 103, 106])

    def test_filter_does_not_modify_original_dataframe(self):
        listings = pd.DataFrame({
            "id": [101, 102, 103],
            "name": ["A", "B", "C"],
        })

        original = listings.copy(deep=True)

        result = filter_available_listings(
            listings, self.database_path
        )

        pd.testing.assert_frame_equal(listings, original)
        self.assertIsNot(result, listings)
        self.assertEqual(result["id"].tolist(), [101, 103])

    def test_missing_id_column_raises_value_error(self):
        listings = pd.DataFrame({"name": ["A", "B"]})

        with self.assertRaisesRegex(ValueError, "original id column"):
            filter_available_listings(
                listings, self.database_path
            )

    def test_missing_database_raises_error(self):
        missing_database = (
            Path(self.temp_dir.name) / "does_not_exist.db"
        )

        listings = pd.DataFrame({"id": [101, 102]})

        with self.assertRaises(sqlite3.OperationalError):
            filter_available_listings(
                listings, missing_database
            )


if __name__ == "__main__":
    unittest.main()
