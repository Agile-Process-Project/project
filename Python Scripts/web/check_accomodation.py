from contextlib import closing
from app import connect_cases_database

with closing(connect_cases_database()) as database:
    table = database.execute(
        """
        SELECT sql
        FROM sqlite_master
        WHERE type = 'table'
          AND name = 'accommodation'
        """
    ).fetchone()

    if table is None:
        print("Accommodation table not found.")
    else:
        print(table["sql"])