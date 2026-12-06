from contextlib import closing
from app import connect_cases_database

with closing(connect_cases_database()) as database:
    properties = database.execute("""
        SELECT property_id, property_name, address,
               monthly_rent_cents, max_occupants,
               availability_status
        FROM accommodation
        ORDER BY property_id DESC
        LIMIT 5
    """).fetchall()

    for property_record in properties:
        print(dict(property_record))