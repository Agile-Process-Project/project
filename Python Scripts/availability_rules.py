"""Check current SQLite availability for the original CSV matching engine."""

import sqlite3
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path


def normalise_listing_id(value):
    try:
        number = Decimal(str(value))
        if (
            not number.is_finite()
            or number != number.to_integral_value()
            or not 0 <= number <= 9223372036854775807
        ):
            return None
        return int(number)
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        return None


def available_source_listing_ids(database_path):
    database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database_uri, uri=True)) as database:
        return {
            row[0]
            for row in database.execute(
                """
                SELECT source_listing_id
                FROM accommodation
                WHERE availability_status = 'available'
                  AND source_listing_id IS NOT NULL
                """
            )
        }


def filter_available_listings(listings, database_path):
    if "id" not in listings.columns:
        raise ValueError("The matching dataset must contain its original id column.")
    allowed_ids = available_source_listing_ids(database_path)
    mask = listings["id"].map(
        lambda value: normalise_listing_id(value) in allowed_ids
    ).astype(bool)
    return listings.loc[mask].copy()
