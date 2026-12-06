import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from decimal import Decimal, InvalidOperation

import click
from flask import (
    Flask, flash, redirect, abort,  render_template, request, session, url_for
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash

app = Flask(__name__)

CASE_STATUSES = ("New", "In Progress", "Closed")

# Keep local account data and the session secret together.
instance_folder = Path(app.instance_path)
instance_folder.mkdir(parents=True, exist_ok=True)

database_path = instance_folder / "accommodation.sqlite3"
secret_path = instance_folder / "secret.key"

if not secret_path.exists():
    secret_path.write_text(secrets.token_hex(32), encoding="utf-8")

app.config["SECRET_KEY"] = secret_path.read_text(encoding="utf-8").strip()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

CSRFProtect(app)


def connect_database():
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection

cases_database_path = Path(__file__).resolve().parent / "HomeMatch.db"


def connect_cases_database():
    connection = sqlite3.connect(
        cases_database_path.as_uri() + "?mode=rw",
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    return connection

@app.cli.command("create-user")
@click.option("--username", prompt=True)
@click.password_option()
def create_user(username, password):
    """Create an account from the terminal."""
    username = username.strip().lower()

    if not username:
        raise click.ClickException("Username cannot be empty.")

    if len(password) < 12:
        raise click.ClickException("Use a password of at least 12 characters.")

    with closing(connect_database()) as database:
        database.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL
            )
        """)

        try:
            database.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password)),
            )
            database.commit()
        except sqlite3.IntegrityError:
            raise click.ClickException("That username already exists.")

    click.echo(f"Account created for {username}.")


@app.route("/")
def home():
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    error = None

    if request.method == "POST":
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")

        if not username or not password:
            error = "Enter your username and password."
        else:
            with closing(connect_database()) as database:
                user = database.execute(
                    "SELECT * FROM users WHERE username = ?",
                    (username,),
                ).fetchone()

            if user is None or not check_password_hash(
                user["password_hash"], password
            ):
                error = "Incorrect username or password."
            else:
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                return redirect(url_for("dashboard"))

    return render_template("login.html", error=error)

@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))

    with closing(connect_cases_database()) as database:
        cases = database.execute(
            """
            SELECT case_id, applicant_name, case_status, updated_at
            FROM cases
            ORDER BY case_id DESC
            """
        ).fetchall()

    return render_template(
        "dashboard.html",
        username=session["username"],
        cases=cases,
    )


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/cases/new", methods=["GET", "POST"])
def create_case():
    if "user_id" not in session:
        return redirect(url_for("login"))

    errors = []
    form = {}

    if request.method == "POST":
        field_names = (
            "applicant_name",
            "applicant_email",
            "applicant_phone",
            "household_size",
            "monthly_budget",
            "minimum_bedrooms",
            "required_locality",
            "accessibility_required",
            "accessibility_details",
            "preferred_property_type",
            "parking_preferred",
            "kitchen_preferred",
        )

        form = {
            name: request.form.get(name, "").strip()
            for name in field_names
        }

        # Required text fields.
        for field, label in (
            ("applicant_name", "Applicant name"),
            ("applicant_email", "Applicant email"),
            ("required_locality", "Required location"),
        ):
            if not form[field]:
                errors.append(f"{label} is required.")

        # Basic email check, alongside the browser's email validation.
        email = form["applicant_email"]
        if email and (
            email.count("@") != 1
            or not all(email.split("@"))
            or any(character.isspace() for character in email)
        ):
            errors.append("Enter a valid email address.")

        # Household size must be a positive whole number.
        try:
            household_size = int(form["household_size"])
            if not 1 <= household_size <= 9223372036854775807:
                raise ValueError
        except ValueError:
            errors.append(
                "Household size must be a positive whole number."
            )

        try:
            minimum_bedrooms = int(form["minimum_bedrooms"])
            if not 0 <= minimum_bedrooms <= 9223372036854775807:
                raise ValueError
        except ValueError:
            errors.append(
                "Minimum bedrooms must be a whole number of zero or more."
            )

        # Convert euros to whole cents without rounding the user's budget.
        try:
            budget = Decimal(form["monthly_budget"])

            if (
                not budget.is_finite()
                or budget < 0
                or budget > Decimal("92233720368547758.07")
            ):
                raise ValueError

            cents = budget * 100

            if cents != cents.to_integral_value():
                raise ValueError

            monthly_budget_cents = int(cents)

        except (InvalidOperation, ValueError, OverflowError):
            errors.append(
                "Enter a non-negative monthly budget "
                "with no more than two decimal places."
            )

        if not errors:
            with closing(connect_cases_database()) as database:
                cursor = database.execute(
                    """
                    INSERT INTO cases (
                        applicant_name,
                        applicant_email,
                        applicant_phone,
                        household_size,
                        monthly_budget_cents,
                        minimum_bedrooms,
                        required_locality,
                        accessibility_required,
                        accessibility_details,
                        preferred_property_type,
                        parking_preferred,
                        kitchen_preferred,
                        created_by
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        form["applicant_name"],
                        form["applicant_email"],
                        form["applicant_phone"] or None,
                        household_size,
                        monthly_budget_cents,
                        minimum_bedrooms,
                        form["required_locality"],
                        int(form["accessibility_required"] == "1"),
                        form["accessibility_details"] or None,
                        form["preferred_property_type"] or None,
                        int(form["parking_preferred"] == "1"),
                        int(form["kitchen_preferred"] == "1"),
                        str(session["user_id"]),
                    ),
                )

                case_id = cursor.lastrowid
                database.commit()

            return redirect(url_for("case_details", case_id=case_id))

    return render_template(
        "create_case.html",
        errors=errors,
        form=form,
    ), 400 if errors else 200

@app.route("/cases/<int:case_id>", methods=["GET", "POST"])
def case_details(case_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    with closing(connect_cases_database()) as database:
        case = database.execute(
            "SELECT * FROM cases WHERE case_id = ?",
            (case_id,),
        ).fetchone()

    if case is None:
        abort(404)

    status_error = None

    if request.method == "POST":
        new_status = request.form.get("case_status", "").strip()

        if new_status not in CASE_STATUSES:
            status_error = "Choose New, In Progress or Closed."
        else:
            with closing(connect_cases_database()) as database:
                with database:
                    cursor = database.execute(
                        """
                        UPDATE cases
                        SET case_status = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE case_id = ?
                        """,
                        (new_status, case_id),
                    )

                    if cursor.rowcount != 1:
                        abort(404)

            return redirect(url_for("case_details", case_id=case_id))

    return render_template(
        "case_details.html",
        case=case,
        case_statuses=CASE_STATUSES,
        status_error=status_error,
    ), 400 if status_error else 200

@app.route("/cases/<int:case_id>/edit", methods=["GET", "POST"])
def edit_case(case_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    with closing(connect_cases_database()) as database:
        case = database.execute(
            "SELECT * FROM cases WHERE case_id = ?",
            (case_id,),
        ).fetchone()

    if case is None:
        abort(404)

    errors = []

    if request.method == "POST":
        field_names = (
            "applicant_name",
            "applicant_email",
            "applicant_phone",
            "household_size",
            "monthly_budget",
            "minimum_bedrooms",
            "required_locality",
            "accessibility_required",
            "accessibility_details",
            "preferred_property_type",
            "parking_preferred",
            "kitchen_preferred",
        )

        form = {
            name: request.form.get(name, "").strip()
            for name in field_names
        }

        # Required text fields.
        for field, label in (
            ("applicant_name", "Applicant name"),
            ("applicant_email", "Applicant email"),
            ("required_locality", "Required location"),
        ):
            if not form[field]:
                errors.append(f"{label} is required.")

        # Validate the email.
        email = form["applicant_email"]

        if email and (
            email.count("@") != 1
            or not all(email.split("@"))
            or any(character.isspace() for character in email)
        ):
            errors.append("Enter a valid email address.")

        # Validate household size.
        try:
            household_size = int(form["household_size"])

            if not 1 <= household_size <= 9223372036854775807:
                raise ValueError

        except ValueError:
            errors.append(
                "Household size must be a positive whole number."
            )

        # Validate minimum bedrooms.
        try:
            minimum_bedrooms = int(form["minimum_bedrooms"])

            if not 0 <= minimum_bedrooms <= 9223372036854775807:
                raise ValueError

        except ValueError:
            errors.append(
                "Minimum bedrooms must be a whole number of zero or more."
            )

        # Convert the budget from euros to whole cents.
        try:
            budget = Decimal(form["monthly_budget"])

            if (
                not budget.is_finite()
                or budget < 0
                or budget > Decimal("92233720368547758.07")
            ):
                raise ValueError

            cents = budget * 100

            if cents != cents.to_integral_value():
                raise ValueError

            monthly_budget_cents = int(cents)

        except (InvalidOperation, ValueError, OverflowError):
            errors.append(
                "Enter a non-negative monthly budget "
                "with no more than two decimal places."
            )

        # Validate checkbox values.
        for field in (
            "accessibility_required",
            "parking_preferred",
            "kitchen_preferred",
        ):
            if form[field] not in ("", "0", "1"):
                errors.append(
                    "Invalid checkbox selection. Please reload the form."
                )

        if not errors:
            with closing(connect_cases_database()) as database:
                with database:
                    cursor = database.execute(
                        """
                        UPDATE cases
                        SET applicant_name = ?,
                            applicant_email = ?,
                            applicant_phone = ?,
                            household_size = ?,
                            monthly_budget_cents = ?,
                            minimum_bedrooms = ?,
                            required_locality = ?,
                            accessibility_required = ?,
                            accessibility_details = ?,
                            preferred_property_type = ?,
                            parking_preferred = ?,
                            kitchen_preferred = ?,
                            updated_at = CURRENT_TIMESTAMP
                        WHERE case_id = ?
                        """,
                        (
                            form["applicant_name"],
                            form["applicant_email"],
                            form["applicant_phone"] or None,
                            household_size,
                            monthly_budget_cents,
                            minimum_bedrooms,
                            form["required_locality"],
                            int(form["accessibility_required"] == "1"),
                            form["accessibility_details"] or None,
                            form["preferred_property_type"] or None,
                            int(form["parking_preferred"] == "1"),
                            int(form["kitchen_preferred"] == "1"),
                            case_id,
                        ),
                    )

                    if cursor.rowcount != 1:
                        abort(404)

            return redirect(
                url_for("case_details", case_id=case_id)
            )

    else:
        # Fill the form with the saved case information.
        form = {
            name: "" if value is None else str(value)
            for name, value in dict(case).items()
        }

        budget_cents = case["monthly_budget_cents"]
        form["monthly_budget"] = (
            f"{budget_cents // 100}.{budget_cents % 100:02d}"
        )

    return render_template(
        "edit_case.html",
        case=case,
        form=form,
        errors=errors,
    ), 400 if errors else 200
@app.route("/accommodation/new", methods=["GET", "POST"])
def add_accommodation():
    if "user_id" not in session:
        return redirect(url_for("login"))

    availability_statuses = (
        ("available", "Available"),
        ("occupied", "Occupied"),
        ("unavailable", "Unavailable"),
        ("unknown", "Unknown"),
    )
    errors = []
    form = {}

    if request.method == "POST":
        field_names = (
            "property_name", "address", "locality", "neighbourhood",
            "property_type", "room_type", "bedrooms", "max_occupants",
            "monthly_rent", "availability_status", "accessibility_info",
        )
        form = {
            name: request.form.get(name, "").strip()
            for name in field_names
        }

        for field, label in (
            ("property_name", "Property name"),
            ("address", "Address"),
            ("locality", "Town or locality"),
            ("property_type", "Property type"),
        ):
            if not form[field]:
                errors.append(f"{label} is required.")

        numbers = {}
        for field, label, minimum, required in (
            ("bedrooms", "Bedrooms", 0, False),
            ("max_occupants", "Maximum occupants", 1, True),
        ):
            if not form[field]:
                numbers[field] = None
                if required:
                    errors.append(f"{label} is required.")
                continue

            try:
                value = int(form[field])
                if not minimum <= value <= 9223372036854775807:
                    raise ValueError
                numbers[field] = value
            except ValueError:
                errors.append(
                    f"{label} must be a whole number of {minimum} or more."
                )

        try:
            rent = Decimal(form["monthly_rent"])
            if (
                not rent.is_finite()
                or rent < 0
                or rent > Decimal("92233720368547758.07")
            ):
                raise ValueError
            cents = rent * 100
            if cents != cents.to_integral_value():
                raise ValueError
            monthly_rent_cents = int(cents)
        except (InvalidOperation, ValueError, OverflowError):
            errors.append(
                "Enter a non-negative monthly rent with no more than "
                "two decimal places."
            )

        if form["availability_status"] not in dict(availability_statuses):
            errors.append("Select a valid availability status.")

        if not errors:
            with closing(connect_cases_database()) as database:
                with database:
                    cursor = database.execute(
                        """
                        INSERT INTO accommodation (
                            property_name, address, locality, neighbourhood,
                            property_type, room_type, bedrooms, max_occupants,
                            monthly_rent_cents, availability_status,
                            accessibility_info
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            form["property_name"],
                            form["address"],
                            form["locality"],
                            form["neighbourhood"] or None,
                            form["property_type"],
                            form["room_type"] or None,
                            numbers["bedrooms"],
                            numbers["max_occupants"],
                            monthly_rent_cents,
                            form["availability_status"],
                            form["accessibility_info"] or None,
                        ),
                    )
                    property_id = cursor.lastrowid

            flash(
                f"Accommodation saved. Property ID: {property_id}.",
                "accommodation_success",
            )
            return redirect(url_for("add_accommodation"))

    return render_template(
        "add_accommodation.html",
        errors=errors,
        form=form,
        availability_statuses=availability_statuses,
    ), 400 if errors else 200

@app.route("/accommodation")
def view_accommodation():
    if "user_id" not in session:
        return redirect(url_for("login"))

    status_options = (
        ("all", "All statuses"),
        ("available", "Available"),
        ("occupied", "Occupied"),
        ("unavailable", "Unavailable"),
        ("unknown", "Unknown"),
    )
    selected_status = request.args.get("status", "all")
    if selected_status not in dict(status_options):
        abort(400)

    try:
        page = int(request.args.get("page", "1"))
    except ValueError:
        abort(404)
    if page < 1:
        abort(404)

    page_size = 50
    where_clause = "" if selected_status == "all" else " WHERE availability_status = ?"
    parameters = () if selected_status == "all" else (selected_status,)

    with closing(connect_cases_database()) as database:
        total = database.execute(
            "SELECT COUNT(*) FROM accommodation" + where_clause,
            parameters,
        ).fetchone()[0]
        total_pages = max(1, (total + page_size - 1) // page_size)
        if page > total_pages:
            abort(404)

        properties = database.execute(
            """
            SELECT property_id, property_name, locality, property_type,
                   bedrooms, max_occupants, monthly_rent_cents,
                   availability_status
            FROM accommodation
            """ + where_clause + """
            ORDER BY property_id DESC
            LIMIT ? OFFSET ?
            """,
            parameters + (page_size, (page - 1) * page_size),
        ).fetchall()

    return render_template(
        "accommodation_list.html",
        properties=properties,
        total=total,
        page=page,
        total_pages=total_pages,
        status_options=status_options,
        selected_status=selected_status,
    )



@app.route("/accommodation/<int:property_id>")
def accommodation_details(property_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    with closing(connect_cases_database()) as database:
        property_record = database.execute(
            "SELECT * FROM accommodation WHERE property_id = ?",
            (property_id,),
        ).fetchone()

    if property_record is None:
        abort(404)

    return render_template(
        "accommodation_details.html",
        property=property_record,
    )
@app.route("/accommodation/<int:property_id>/edit", methods=["GET", "POST"])
def edit_accommodation(property_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    with closing(connect_cases_database()) as database:
        property_record = database.execute(
            "SELECT * FROM accommodation WHERE property_id = ?",
            (property_id,),
        ).fetchone()

    if property_record is None:
        abort(404)

    availability_statuses = (
        ("available", "Available"),
        ("occupied", "Occupied"),
        ("unavailable", "Unavailable"),
        ("unknown", "Unknown"),
    )
    field_names = (
        "property_name", "address", "locality", "neighbourhood",
        "property_type", "room_type", "bedrooms", "max_occupants",
        "monthly_rent", "availability_status", "accessibility_info",
    )
    errors = []

    if request.method == "POST":
        form = {
            name: request.form.get(name, "").strip()
            for name in field_names
        }

        for field, label in (
            ("property_name", "Property name"),
            ("address", "Address"),
            ("locality", "Town or locality"),
            ("property_type", "Property type"),
        ):
            if not form[field]:
                errors.append(f"{label} is required.")

        numbers = {}
        for field, label, minimum in (
            ("bedrooms", "Bedrooms", 0),
            ("max_occupants", "Maximum occupants", 1),
        ):
            if not form[field]:
                numbers[field] = None
                continue

            try:
                value = int(form[field])
                if not minimum <= value <= 9223372036854775807:
                    raise ValueError
                numbers[field] = value
            except ValueError:
                errors.append(
                    f"{label} must be a whole number of {minimum} or more."
                )

        monthly_rent_cents = None
        if form["monthly_rent"]:
            try:
                rent = Decimal(form["monthly_rent"])
                if (
                    not rent.is_finite()
                    or rent < 0
                    or rent > Decimal("92233720368547758.07")
                ):
                    raise ValueError
                cents = rent * 100
                if cents != cents.to_integral_value():
                    raise ValueError
                monthly_rent_cents = int(cents)
            except (InvalidOperation, ValueError, OverflowError):
                errors.append(
                    "Enter a non-negative monthly rent with no more than "
                    "two decimal places, or leave it blank if unknown."
                )

        if form["availability_status"] not in dict(availability_statuses):
            errors.append("Select a valid availability status.")

        if not errors:
            with closing(connect_cases_database()) as database:
                with database:
                    cursor = database.execute(
                        """
                        UPDATE accommodation
                        SET property_name = ?, address = ?, locality = ?,
                            neighbourhood = ?, property_type = ?, room_type = ?,
                            bedrooms = ?, max_occupants = ?, monthly_rent_cents = ?,
                            availability_status = ?, accessibility_info = ?
                        WHERE property_id = ?
                        """,
                        (
                            form["property_name"],
                            form["address"],
                            form["locality"],
                            form["neighbourhood"] or None,
                            form["property_type"],
                            form["room_type"] or None,
                            numbers["bedrooms"],
                            numbers["max_occupants"],
                            monthly_rent_cents,
                            form["availability_status"],
                            form["accessibility_info"] or None,
                            property_id,
                        ),
                    )
                    if cursor.rowcount != 1:
                        abort(404)

            return redirect(
                url_for("accommodation_details", property_id=property_id)
            )

    else:
        form = {
            name: "" if property_record[name] is None else str(property_record[name])
            for name in field_names
            if name != "monthly_rent"
        }
        rent_cents = property_record["monthly_rent_cents"]
        form["monthly_rent"] = (
            "" if rent_cents is None
            else f"{rent_cents // 100}.{rent_cents % 100:02d}"
        )

    return render_template(
        "edit_accommodation.html",
        property=property_record,
        form=form,
        errors=errors,
        availability_statuses=availability_statuses,
    ), 400 if errors else 200

