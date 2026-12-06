"""Read-only check of live availability used by the original matching runner."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from availability_rules import filter_available_listings, normalise_listing_id


root = Path(__file__).resolve().parent
database_path = root / "web" / "HomeMatch.db"
listings = pd.read_csv(root / "listings_clustered.csv", usecols=["id"])
eligible = filter_available_listings(listings, database_path)
csv_ids = {normalise_listing_id(value) for value in listings["id"]}
eligible_ids = {normalise_listing_id(value) for value in eligible["id"]}
csv_ids.discard(None)
eligible_ids.discard(None)

print("CSV listings:", len(listings))
print("Matching candidates currently marked Available:", len(eligible))

with closing(sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)) as database:
    database.row_factory = sqlite3.Row
    records = database.execute(
        """
        SELECT property_id, source_listing_id, availability_status
        FROM accommodation
        WHERE source_listing_id IS NOT NULL
        ORDER BY property_id DESC
        """
    ).fetchall()

allowed_ids = {
    record["source_listing_id"]
    for record in records
    if record["availability_status"] == "available"
}
if not eligible_ids.issubset(allowed_ids):
    raise AssertionError("Matching candidates include a property without confirmed availability.")

test_property = next(
    (record for record in records if record["source_listing_id"] in csv_ids),
    None,
)
if test_property is None:
    raise RuntimeError("No imported property has a source ID in the matching CSV. Check the dataset and source_listing_id mapping.")

included = test_property["source_listing_id"] in eligible_ids
expected = test_property["availability_status"] == "available"
if included != expected:
    raise AssertionError("The test property's matching eligibility does not match its saved availability.")

print("PASS: matching candidates contain only confirmed Available listings.")
print("Property to use in browser test:", test_property["property_id"])
print("Source listing ID:", test_property["source_listing_id"])
print("Current status:", test_property["availability_status"])
print("Included in matching candidates:", "Yes" if included else "No")
print("This check did not change database records or create recommendations.")
