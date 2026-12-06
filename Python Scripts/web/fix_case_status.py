import sqlite3
from contextlib import closing
from pathlib import Path

database = Path(
    r"C:\Users\sam\Downloads\Agile Data\Agile Data\web\HomeMatch.db"
)

# Open the existing file; never silently create another database.
database_uri = database.resolve().as_uri() + "?mode=rw"

with closing(
    sqlite3.connect(database_uri, uri=True, timeout=5)
) as connection:
    existing = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'trigger' AND tbl_name = 'cases'"
        )
    }

    if "cases_validate_status_update" not in existing:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TRIGGER cases_validate_status_update
                BEFORE UPDATE OF case_status ON cases
                FOR EACH ROW
                WHEN NEW.case_status IS NULL
                  OR NEW.case_status NOT IN (
                      'New', 'In Progress', 'Closed'
                  )
                BEGIN
                    SELECT RAISE(
                        ABORT,
                        'Case status must be New, In Progress or Closed'
                    );
                END;
            """)
        print("Update trigger created and committed.")
    else:
        print("Update trigger was already saved.")

# Verify using a separate connection after closing the first.
with closing(
    sqlite3.connect(database_uri, uri=True, timeout=5)
) as verification:
    print("Triggers saved in the database:")
    for row in verification.execute("""
        SELECT name
        FROM sqlite_master
        WHERE type = 'trigger'
          AND name IN (
              'cases_validate_status_insert',
              'cases_validate_status_update'
          )
        ORDER BY name
    """):
        print(row[0])
        with closing(
                sqlite3.connect(database_uri, uri=True, timeout=5)
        ) as connection:
            case = connection.execute(
                "SELECT case_id FROM cases ORDER BY case_id LIMIT 1"
            ).fetchone()

            if case is None:
                raise RuntimeError("No existing case found for testing.")

            case_id = case[0]
            connection.execute("BEGIN")

            try:
                # Check all three allowed statuses.
                for status in ("New", "In Progress", "Closed"):
                    connection.execute(
                        "UPDATE cases SET case_status = ? WHERE case_id = ?",
                        (status, case_id),
                    )
                    saved = connection.execute(
                        "SELECT case_status FROM cases WHERE case_id = ?",
                        (case_id,),
                    ).fetchone()[0]

                    assert saved == status
                    print(f"PASS: accepted {status}")

                # Check invalid statuses for both updates and inserts.
                for status in ("Invalid", "", None):
                    statements = [
                        (
                            "update",
                            "UPDATE cases SET case_status = ? WHERE case_id = ?",
                            (status, case_id),
                        ),
                        (
                            "insert",
                            """INSERT INTO cases (
                                applicant_name, applicant_email, household_size,
                                monthly_budget_cents, minimum_bedrooms,
                                required_locality, case_status
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            ("Status Test", "test@example.com", 1,
                             100000, 1, "Cork", status),
                        ),
                    ]

                    for operation, sql, parameters in statements:
                        try:
                            connection.execute(sql, parameters)
                        except sqlite3.IntegrityError as error:
                            if "Case status must be" not in str(error):
                                raise
                            print(f"PASS: rejected {status!r} on {operation}")
                        else:
                            raise AssertionError(
                                f"Invalid status accepted on {operation}"
                            )
            finally:
                connection.rollback()
                print("Test changes rolled back.")