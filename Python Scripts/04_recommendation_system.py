import pandas as pd
import json
from pathlib import Path
from availability_rules import filter_available_listings


# ============================================================
# STEP 1: LOAD DATASET AND CATEGORY MAPPINGS
# ============================================================

df = pd.read_csv("listings_clustered.csv")

with open("category_mappings.json", "r", encoding="utf-8") as file:
    category_mappings = json.load(file)

property_type_mapping = category_mappings["property_type"]
room_type_mapping = category_mappings["room_type"]
bed_type_mapping = category_mappings["bed_type"]

property_type_reverse = {
    value: key for key, value in property_type_mapping.items()
}

room_type_reverse = {
    value: key for key, value in room_type_mapping.items()
}

bed_type_reverse = {
    value: key for key, value in bed_type_mapping.items()
}

print("Dataset loaded successfully.")
print("Category mappings loaded successfully.")
print("Dataset shape:", df.shape)


# ============================================================
# STEP 2: VALIDATE REQUIRED COLUMNS
# ============================================================

required_columns = [
    "id",
    "accommodates",
    "guests_included",
    "bedrooms",
    "beds",
    "bathrooms",
    "price",
    "extra_people",
    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded",
    "amenities_has_wifi",
    "amenities_has_kitchen",
    "amenities_has_parking",
    "amenities_has_ac",
    "amenities_count",
    "transit_has_bus",
    "transit_has_train_tram",
    "house_rules_has_pets",
    "latitude",
    "longitude"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns in listings_clustered.csv: "
        f"{missing_columns}"
    )

print("All required columns are present.")


# ============================================================
# STEP 3: CONVERT NUMERIC COLUMNS
# ============================================================

numeric_columns = [
    "accommodates",
    "guests_included",
    "bedrooms",
    "beds",
    "bathrooms",
    "price",
    "extra_people",
    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded",
    "amenities_has_wifi",
    "amenities_has_kitchen",
    "amenities_has_parking",
    "amenities_has_ac",
    "amenities_count",
    "transit_has_bus",
    "transit_has_train_tram",
    "house_rules_has_pets",
    "latitude",
    "longitude"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Missing additional guest charges are treated as zero
df["extra_people"] = df["extra_people"].fillna(0)

# Remove listings missing essential information
df = df.dropna(
    subset=[
        "accommodates",
        "guests_included",
        "bedrooms",
        "beds",
        "price"
    ]
)

print("Numeric conversion completed.")


# ============================================================
# STEP 4: PROPERTY TYPE GROUPS
# ============================================================

property_type_groups = {

    1: {
        "name": "Apartment",
        "types": [
            "Apartment",
            "Aparthotel",
            "Serviced apartment"
        ]
    },

    2: {
        "name": "House",
        "types": [
            "House",
            "Townhouse",
            "Villa"
        ]
    },

    3: {
        "name": "Private accommodation",
        "types": [
            "Guesthouse",
            "Guest suite",
            "Bed and breakfast"
        ]
    },

    4: {
        "name": "Hotel accommodation",
        "types": [
            "Hotel",
            "Boutique hotel",
            "Hostel"
        ]
    },

    5: {
        "name": "Holiday accommodation",
        "types": [
            "Cottage",
            "Cabin",
            "Bungalow",
            "Chalet"
        ]
    },

    6: {
        "name": "Unique accommodation",
        "types": [
            "Boat",
            "Barn",
            "Castle",
            "Farm stay",
            "Hut",
            "Igloo",
            "Lighthouse",
            "Loft",
            "Tiny house",
            "Tipi",
            "Camper/RV",
            "Earth house",
            "Casa particular (Cuba)",
            "Other"
        ]
    },

    7: {
        "name": "Condominium",
        "types": [
            "Condominium"
        ]
    }
}


# ============================================================
# STEP 5: INPUT VALIDATION FUNCTIONS
# ============================================================

def ask_positive_integer(question):

    while True:
        try:
            value = int(input(question))

            if value > 0:
                return value

            print("Please enter a number greater than zero.")

        except ValueError:
            print("Invalid input. Please enter a whole number.")


def ask_positive_float(question):

    while True:
        try:
            value = float(input(question))

            if value >= 0:
                return value

            print("Please enter a non-negative number.")

        except ValueError:
            print("Invalid input. Please enter a valid number.")


def numbered_yes_no_menu(title):

    print(f"\n{title}")
    print("1. Yes")
    print("2. No")

    while True:

        choice = input("Enter your choice: ").strip().casefold()

        if choice in ["1", "yes", "y"]:
            return 1

        if choice in ["2", "no", "n"]:
            return 0

        print("Invalid choice. Enter 1, Yes, 2 or No.")


def numbered_any_menu(title):

    print(f"\n{title}")
    print("1. Yes")
    print("2. No")
    print("3. Any")

    while True:

        choice = input("Enter your choice: ").strip().casefold()

        if choice in ["1", "yes", "y"]:
            return 1

        if choice in ["2", "no", "n"]:
            return 0

        if choice in ["3", "any"]:
            return None

        print("Invalid choice. Enter 1, Yes, 2, No or 3, Any.")


# ============================================================
# STEP 6: PROPERTY TYPE MENU - MULTIPLE SELECTIONS
# ============================================================


def numbered_property_type_menu():

    print("\nPreferred Property Type")
    print("You can select multiple property types.")
    print("Enter numbers or category names separated by commas.")

    for number, group in property_type_groups.items():
        print(f"{number}. {group['name']}")

    print("8. Any")
    print("9. Display property types included in each category")

    group_lookup = {}

    for number, group in property_type_groups.items():
        group_lookup[str(number)] = number
        group_lookup[group["name"].casefold()] = number

    while True:

        choice = input(
            "\nEnter your choices separated by commas: "
        ).strip()

        selections = [
            item.strip().casefold()
            for item in choice.split(",")
            if item.strip()
        ]

        if not selections:
            print("Please enter at least one choice.")
            continue

        # Display the property types within each category
        if selections == ["9"]:

            print("\nPROPERTY TYPES INCLUDED IN EACH CATEGORY")
            print("=" * 50)

            for number, group in property_type_groups.items():

                print(f"\n{number}. {group['name']}")

                for property_type in group["types"]:
                    print(f"   - {property_type}")

            print("\n8. Any")
            print("9. Return to property type selection")

            continue

        if selections == ["8"] or selections == ["any"]:
            return None

        if "8" in selections or "any" in selections:
            print("Any cannot be combined with other choices.")
            continue

        selected_groups = []
        valid = True

        for selection in selections:

            if selection not in group_lookup:
                valid = False
                break

            group_number = group_lookup[selection]

            if group_number not in selected_groups:
                selected_groups.append(group_number)

        if not valid:
            print("Invalid choice. Please enter valid numbers or names.")
            continue

        selected_types = []

        for group_number in selected_groups:

            group_types = property_type_groups[group_number]["types"]

            for property_type in group_types:

                if (
                    property_type in property_type_mapping
                    and property_type not in selected_types
                ):
                    selected_types.append(property_type)

        return selected_types


# ============================================================
# STEP 7: ROOM TYPE MENU
# ============================================================

def numbered_room_type_menu():

    print("\nRequired Room Type")
    print("1. Entire home/apt")
    print("2. Private room")
    print("3. Shared room")
    print("4. Any")

    options = {
        "1": room_type_mapping["Entire home/apt"],
        "2": room_type_mapping["Private room"],
        "3": room_type_mapping["Shared room"],
        "4": None,
        "entire home/apt": room_type_mapping["Entire home/apt"],
        "private room": room_type_mapping["Private room"],
        "shared room": room_type_mapping["Shared room"],
        "any": None
    }

    while True:

        choice = input("Enter your choice: ").strip().casefold()

        if choice in options:
            return options[choice]

        print("Invalid choice. Enter a number or room type name.")


# ============================================================
# STEP 8: BED TYPE MENU
# ============================================================

def numbered_category_menu(title, mapping):

    print(f"\n{title}")

    categories = sorted(
        mapping.keys(),
        key=lambda x: (x.casefold() != "real bed", x.casefold())
    )

    for number, category in enumerate(categories, start=1):
        print(f"{number}. {category}")

    print(f"{len(categories) + 1}. Any")

    category_lookup = {
        category.casefold(): category
        for category in categories
    }

    while True:

        choice = input("Enter your choice: ").strip().casefold()

        if choice in ["any", str(len(categories) + 1)]:
            return None

        if choice in category_lookup:
            return mapping[category_lookup[choice]]

        if choice.isdigit():

            number = int(choice)

            if 1 <= number <= len(categories):
                return mapping[categories[number - 1]]

        print("Invalid choice. Enter a number or category name.")


# ============================================================
# STEP 9: COLLECT USER PREFERENCES
# ============================================================

def collect_preferences():

    print("\n====================================")
    print("       AIRBNB RECOMMENDATION")
    print("====================================")

    preferences = {}

    print("\n--- Essential Requirements ---")
    print("Please provide the following information so we can")
    print("find Airbnb properties that meet your main requirements.")
    print("These requirements will be used to filter the listings.")

    print("\nInput instructions:")
    print("- For numbered menus, enter either the number or the option name.")
    print("- For Yes/No questions, enter 1 or Yes, or 2 or No.")
    print("- Where available, you can select Any to leave a preference open.")

    preferences["number_of_guests"] = ask_positive_integer(
        "\nHow many guests? "
    )

    preferences["min_bedrooms"] = ask_positive_integer(
        "Minimum number of bedrooms: "
    )

    preferences["min_beds"] = ask_positive_integer(
        "Minimum number of beds: "
    )

    preferences["max_price"] = ask_positive_float(
        "Maximum adjusted price per night (€): "
    )

    preferences["required_room_type"] = numbered_room_type_menu()

    preferences["require_wifi"] = numbered_yes_no_menu(
        "Is Wi-Fi required?"
    )

    preferences["require_public_transport"] = numbered_yes_no_menu(
        "Is public transport nearby required?"
    )

    print("\n--- Flexible Preferences ---")
    print("You can use the numbers shown or type the option names.")
    print("For Yes/No/Any questions, you can enter the number or the word.")

    preferences["preferred_property_types"] = (
        numbered_property_type_menu()
    )

    preferences["preferred_bed_type"] = numbered_category_menu(
        "Preferred Bed Type",
        bed_type_mapping
    )

    preferences["prefer_kitchen"] = numbered_any_menu(
        "Do you prefer a kitchen?"
    )

    preferences["prefer_parking"] = numbered_any_menu(
        "Do you prefer parking?"
    )

    preferences["prefer_ac"] = numbered_any_menu(
        "Do you prefer air conditioning?"
    )

    # No cluster selection is required.
    # Listings from both clusters are considered automatically.

    return preferences


# ============================================================
# STEP 10: DISPLAY USER PREFERENCES
# ============================================================

def display_preferences(preferences):

    print("\n====================================")
    print("       CONFIRM YOUR SELECTIONS")
    print("====================================")

    print("\nEssential Requirements")

    print("Number of guests:", preferences["number_of_guests"])
    print("Minimum bedrooms:", preferences["min_bedrooms"])
    print("Minimum beds:", preferences["min_beds"])
    print(
        "Maximum adjusted nightly price:",
        f"€{preferences['max_price']:.2f}"
    )

    room_type = preferences["required_room_type"]

    print(
        "Required room type:",
        room_type_reverse.get(room_type, "Any")
        if room_type is not None else "Any"
    )

    print(
        "Wi-Fi required:",
        "Yes" if preferences["require_wifi"] == 1 else "No"
    )

    print(
        "Public transport required:",
        "Yes" if preferences["require_public_transport"] == 1
        else "No"
    )

    print("\nFlexible Preferences")

    property_types = preferences["preferred_property_types"]

    if property_types is None:
        property_display = "Any"
    else:
        selected_groups = [
            group["name"]
            for group in property_type_groups.values()
            if any(
                property_type in group["types"]
                for property_type in property_types
            )
        ]

        property_display = ", ".join(selected_groups)

    print("Preferred property types:", property_display)

    bed_type = preferences["preferred_bed_type"]

    print(
        "Preferred bed type:",
        bed_type_reverse.get(bed_type, "Any")
        if bed_type is not None else "Any"
    )

    for key, label in [
        ("prefer_kitchen", "Kitchen"),
        ("prefer_parking", "Parking"),
        ("prefer_ac", "Air conditioning")
    ]:

        value = preferences[key]

        if value is None:
            display_value = "Any"
        else:
            display_value = "Yes" if value == 1 else "No"

        print(f"{label}: {display_value}")

    print("Listings from both clusters: Yes")

    print("\n====================================")
    print("1. Change a specific entry")
    print("2. Start again")
    print("3. Continue and find recommendations")


# ============================================================
# STEP 11: EDIT A PREFERENCE
# ============================================================

def edit_preference(preferences):

    editable_options = {
        1: ("number_of_guests", "Number of guests"),
        2: ("min_bedrooms", "Minimum bedrooms"),
        3: ("min_beds", "Minimum beds"),
        4: ("max_price", "Maximum nightly price"),
        5: ("required_room_type", "Required room type"),
        6: ("require_wifi", "Wi-Fi requirement"),
        7: ("require_public_transport", "Public transport requirement"),
        8: ("preferred_property_types", "Preferred property type"),
        9: ("preferred_bed_type", "Preferred bed type"),
        10: ("prefer_kitchen", "Kitchen preference"),
        11: ("prefer_parking", "Parking preference"),
        12: ("prefer_ac", "Air conditioning preference")
    }

    print("\nWhich entry would you like to change?")

    for number, (_, label) in editable_options.items():
        print(f"{number}. {label}")

    while True:

        choice = input("Enter the number to edit: ").strip()

        if choice.isdigit() and int(choice) in editable_options:
            break

        print("Invalid choice.")

    key, label = editable_options[int(choice)]

    print(f"\nChanging: {label}")

    if key in ["number_of_guests", "min_bedrooms", "min_beds"]:

        preferences[key] = ask_positive_integer(
            f"Enter {label.lower()}: "
        )

    elif key == "max_price":

        preferences[key] = ask_positive_float(
            "Enter maximum adjusted price per night (€): "
        )

    elif key == "required_room_type":

        preferences[key] = numbered_room_type_menu()

    elif key in [
        "require_wifi",
        "require_public_transport"
    ]:

        preferences[key] = numbered_yes_no_menu(label)

    elif key == "preferred_property_types":

        preferences[key] = numbered_property_type_menu()

    elif key == "preferred_bed_type":

        preferences[key] = numbered_category_menu(
            "Preferred Bed Type",
            bed_type_mapping
        )

    elif key in [
        "prefer_kitchen",
        "prefer_parking",
        "prefer_ac"
    ]:

        preferences[key] = numbered_any_menu(label)

    print(f"{label} updated successfully.")


# ============================================================
# STEP 12: USER CONFIRMATION LOOP
# ============================================================

while True:

    user_preferences = collect_preferences()

    while True:

        display_preferences(user_preferences)

        confirmation = input(
            "\nEnter your choice (1-3): "
        ).strip().casefold()

        if confirmation in ["1", "change"]:
            edit_preference(user_preferences)

        elif confirmation in ["2", "restart"]:
            print("\nRestarting preference selection...")
            break

        elif confirmation in ["3", "continue"]:
            print("\nPreferences confirmed.")
            break

        else:
            print(
                "Invalid choice. Enter 1, Change, 2, Restart "
                "or 3, Continue."
            )

    if confirmation in ["3", "continue"]:
        break


# ============================================================
# STEP 13: EXTRACT CONFIRMED PREFERENCES
# ============================================================

number_of_guests = user_preferences["number_of_guests"]
min_bedrooms = user_preferences["min_bedrooms"]
min_beds = user_preferences["min_beds"]
max_price = user_preferences["max_price"]

required_room_type = user_preferences["required_room_type"]
require_wifi = user_preferences["require_wifi"]
require_public_transport = user_preferences["require_public_transport"]

preferred_property_types = user_preferences["preferred_property_types"]
preferred_bed_type = user_preferences["preferred_bed_type"]

prefer_kitchen = user_preferences["prefer_kitchen"]
prefer_parking = user_preferences["prefer_parking"]
prefer_ac = user_preferences["prefer_ac"]


# ============================================================
# STEP 14: CALCULATE ADJUSTED NIGHTLY PRICE
# ============================================================

df["additional_guests"] = (
    number_of_guests - df["guests_included"]
).clip(lower=0)

df["adjusted_price"] = (
    df["price"] +
    (df["additional_guests"] * df["extra_people"])
)

print("\nAdjusted nightly prices calculated.")


# ============================================================
# STEP 15: APPLY COMPULSORY FILTERS
# ============================================================

availability_database_path = Path(__file__).resolve().parent / "web" / "HomeMatch.db"
filtered = filter_available_listings(df, availability_database_path)
print("Listings confirmed available in HomeMatch:", len(filtered))

# Maximum guest capacity
filtered = filtered[
    filtered["accommodates"] >= number_of_guests
]

# Minimum bedrooms
filtered = filtered[
    filtered["bedrooms"] >= min_bedrooms
]

# Minimum beds
filtered = filtered[
    filtered["beds"] >= min_beds
]

# Maximum adjusted nightly price
filtered = filtered[
    filtered["adjusted_price"] <= max_price
]

# Required room type
if required_room_type is not None:

    filtered = filtered[
        filtered["room_type_encoded"] == required_room_type
    ]

# Wi-Fi requirement
if require_wifi == 1:

    filtered = filtered[
        filtered["amenities_has_wifi"] == 1
    ]

# Public transport requirement
if require_public_transport == 1:

    filtered = filtered[
        (
            (filtered["transit_has_bus"] == 1) |
            (filtered["transit_has_train_tram"] == 1)
        )
    ]

print("\nCompulsory filtering completed.")

print(
    "Listings meeting compulsory requirements:",
    len(filtered)
)

print("Listings from both clusters were considered.")


# ============================================================
# STEP 16: CALCULATE FLEXIBLE PREFERENCE SCORES
# ============================================================

recommendations = filtered.copy()

flexible_checks = []


# Preferred property types
if preferred_property_types is not None:

    preferred_property_ids = [
        property_type_mapping[property_type]
        for property_type in preferred_property_types
    ]

    flexible_checks.append(
        recommendations["property_type_encoded"]
        .isin(preferred_property_ids)
        .astype(int)
    )


# Preferred bed type
if preferred_bed_type is not None:

    flexible_checks.append(
        (
            recommendations["bed_type_encoded"]
            == preferred_bed_type
        ).astype(int)
    )


# Kitchen preference
if prefer_kitchen is not None:

    flexible_checks.append(
        (
            recommendations["amenities_has_kitchen"]
            == prefer_kitchen
        ).astype(int)
    )


# Parking preference
if prefer_parking is not None:

    flexible_checks.append(
        (
            recommendations["amenities_has_parking"]
            == prefer_parking
        ).astype(int)
    )


# Air conditioning preference
if prefer_ac is not None:

    flexible_checks.append(
        (
            recommendations["amenities_has_ac"]
            == prefer_ac
        ).astype(int)
    )


# Calculate preference score
if len(flexible_checks) > 0:

    recommendations["preference_score"] = (
        pd.concat(flexible_checks, axis=1).mean(axis=1) * 100
    )

else:

    recommendations["preference_score"] = 100.0


print("\nPreference scores calculated.")


# ============================================================
# STEP 17: SORT RECOMMENDATIONS
# ============================================================

recommendations = recommendations.sort_values(
    by=["preference_score", "adjusted_price"],
    ascending=[False, True]
)

print("\nRecommendations ranked successfully.")


# ============================================================
# STEP 18: ADD READABLE CATEGORY NAMES
# ============================================================

recommendations["property_type"] = (
    recommendations["property_type_encoded"]
    .map(property_type_reverse)
)

recommendations["room_type"] = (
    recommendations["room_type_encoded"]
    .map(room_type_reverse)
)

recommendations["bed_type"] = (
    recommendations["bed_type_encoded"]
    .map(bed_type_reverse)
)


# Recheck current status after preference scoring and before showing/exporting results.
recommendations = filter_available_listings(recommendations, availability_database_path)

# ============================================================
# STEP 19: DISPLAY TOP RECOMMENDATIONS
# ============================================================

print("\n====================================")
print("       TOP AIRBNB RECOMMENDATIONS")
print("====================================")

if recommendations.empty:

    print("\nNo listings match your requirements.")
    print("Try increasing your budget or relaxing some requirements.")

else:

    display_columns = [
        "id",
        "property_type",
        "accommodates",
        "room_type",
        "bed_type",
        "beds",
        "bathrooms",
        "price",
        "adjusted_price",
        "preference_score"
    ]

    print(
        recommendations[display_columns]
        .head(10)
        .to_string(
            index=False,
            formatters={
                "price": lambda value: f"€{value:.2f}",
                "adjusted_price": lambda value: f"€{value:.2f}",
                "preference_score": lambda value: f"{value:.2f}%"
            }
        )
    )

    print("\nTotal recommendations:", len(recommendations))

    # --------------------------------------------------------
    # PREFERENCE SCORE DISTRIBUTION
    # --------------------------------------------------------

    print("\nPREFERENCE SCORE DISTRIBUTION")
    print("=" * 50)

    if not recommendations.empty:

        score_distribution = (
            recommendations["preference_score"]
            .round(2)
            .value_counts()
            .sort_index(ascending=False)
        )

        score_table = pd.DataFrame({
            "Preference Score": [
                f"{score:.2f}%"
                for score in score_distribution.index
            ],
            "Number of Properties": score_distribution.values
        })

        print(score_table.to_string(index=False))


# ============================================================
# STEP 20: SAVE RECOMMENDATIONS TO CSV
# ============================================================

output_columns = [
    "id",
    "property_type",
    "accommodates",
    "room_type",
    "bed_type",
    "beds",
    "bathrooms",
    "price",
    "adjusted_price",
    "preference_score",
    "house_rules_has_pets",
    "transit_has_bus",
    "transit_has_train_tram",
    "latitude",
    "longitude"
]

missing_output_columns = [
    column for column in output_columns
    if column not in recommendations.columns
]

if missing_output_columns:

    raise ValueError(
        f"Missing output columns: {missing_output_columns}"
    )

final_recommendations = recommendations[
    output_columns
].copy()

# Save the CSV
output_filename = "airbnb_recommendations.csv"

try:

    final_recommendations.to_csv(
        output_filename,
        index=False
    )

    print("\n====================================")
    print("Recommendation process completed.")
    print("====================================")

    print(
        "Number of recommendations:",
        len(final_recommendations)
    )

    print("Output file:", output_filename)
    print("Output shape:", final_recommendations.shape)
    print("Output columns:", list(final_recommendations.columns))

except PermissionError:

    print("\nUnable to overwrite airbnb_recommendations.csv.")
    print("Please close the CSV file if it is open in Excel.")

    output_filename = "airbnb_recommendations_updated.csv"

    final_recommendations.to_csv(
        output_filename,
        index=False
    )

    print("Recommendations saved as:", output_filename)