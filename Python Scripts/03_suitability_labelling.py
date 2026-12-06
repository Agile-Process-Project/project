
import pandas as pd
import numpy as np
import json

# ================================================================
# 1. LOAD CLEANED DATASET AND CATEGORY MAPPINGS
# ================================================================

INPUT_FILE = "listings_cleaned_encoded.csv"
OUTPUT_FILE = "listings_with_suitability.csv"
MAPPING_FILE = "category_mappings.json"

df = pd.read_csv(INPUT_FILE)

print("Dataset loaded successfully.")
print("Original dataset shape:", df.shape)

# Load category mappings created by 01_data_cleaning.py
with open(MAPPING_FILE, "r", encoding="utf-8") as file:
    category_mappings = json.load(file)

room_type_mapping = category_mappings["room_type"]
property_type_mapping = category_mappings["property_type"]
bed_type_mapping = category_mappings["bed_type"]

# Get the correct numerical ID for Private room
private_room_id = room_type_mapping["Private room"]

print("\nCategory mappings loaded successfully.")
print("Private room ID:", private_room_id)


# ================================================================
# 2. DEFINE USER PROFILES
# ================================================================

# Compulsory requirements:
# Listings must satisfy ALL compulsory requirements.
#
# Flexible preferences:
# Listings receive points for satisfying these preferences.

user_profiles = [

    # Profile 1: Family or group
    {
        "profile_id": 1,

        "min_accommodates": 4,
        "min_bedrooms": 2,
        "min_beds": 2,
        "max_price": 150,

        "required_room_type": None,
        "require_wifi": True,

        "preferred_property_type": None,
        "preferred_bed_type": None,

        "prefer_kitchen": True,
        "prefer_parking": True,
        "prefer_ac": False
    },

    # Profile 2: Budget traveller
    {
        "profile_id": 2,

        "min_accommodates": 2,
        "min_bedrooms": 1,
        "min_beds": 1,
        "max_price": 100,

        "required_room_type": private_room_id,
        "require_wifi": True,

        "preferred_property_type": None,
        "preferred_bed_type": None,

        "prefer_kitchen": True,
        "prefer_parking": False,
        "prefer_ac": False
    },

    # Profile 3: Large group or luxury traveller
    {
        "profile_id": 3,

        "min_accommodates": 6,
        "min_bedrooms": 3,
        "min_beds": 3,
        "max_price": 250,

        "required_room_type": None,
        "require_wifi": True,

        "preferred_property_type": None,
        "preferred_bed_type": None,

        "prefer_kitchen": True,
        "prefer_parking": True,
        "prefer_ac": True
    },

    # Profile 4: Low-budget traveller
    {
        "profile_id": 4,

        "min_accommodates": 2,
        "min_bedrooms": 1,
        "min_beds": 1,
        "max_price": 80,

        "required_room_type": private_room_id,
        "require_wifi": False,

        "preferred_property_type": None,
        "preferred_bed_type": None,

        "prefer_kitchen": False,
        "prefer_parking": False,
        "prefer_ac": False
    }
]


# ================================================================
# 3. CHECK REQUIRED DATASET COLUMNS
# ================================================================

required_columns = [
    "accommodates",
    "bedrooms",
    "beds",
    "price",

    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded",

    "amenities_has_wifi",
    "amenities_has_kitchen",
    "amenities_has_parking",
    "amenities_has_ac"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

print("\nAll required dataset columns are present.")


# ================================================================
# 4. CONVERT RELEVANT COLUMNS TO NUMERIC
# ================================================================

for col in required_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

print("Required columns converted to numeric format.")


# ================================================================
# 5. CREATE SUITABILITY LABELS
# ================================================================

def create_suitability_labels(listings, profile):

    result = listings.copy()

    compulsory_checks = []
    preference_checks = []

    # ------------------------------------------------------------
    # COMPULSORY REQUIREMENTS
    # ------------------------------------------------------------

    # Minimum guest capacity
    compulsory_checks.append(
        result["accommodates"] >= profile["min_accommodates"]
    )

    # Minimum bedrooms
    compulsory_checks.append(
        result["bedrooms"] >= profile["min_bedrooms"]
    )

    # Minimum beds
    compulsory_checks.append(
        result["beds"] >= profile["min_beds"]
    )

    # Maximum price
    compulsory_checks.append(
        result["price"] <= profile["max_price"]
    )

    # Required room type, if specified
    if profile["required_room_type"] is not None:

        compulsory_checks.append(
            result["room_type_encoded"]
            == profile["required_room_type"]
        )

    # Wi-Fi requirement, if enabled
    if profile["require_wifi"]:

        compulsory_checks.append(
            result["amenities_has_wifi"] == 1
        )

    # All compulsory requirements must be satisfied
    compulsory_df = pd.concat(
        compulsory_checks,
        axis=1
    )

    result["suitability"] = (
        compulsory_df.fillna(False)
        .all(axis=1)
        .astype(int)
    )

    # ------------------------------------------------------------
    # FLEXIBLE PREFERENCES
    # ------------------------------------------------------------

    # Preferred property type
    if profile["preferred_property_type"] is not None:

        preference_checks.append(
            result["property_type_encoded"]
            == profile["preferred_property_type"]
        )

    # Preferred bed type
    if profile["preferred_bed_type"] is not None:

        preference_checks.append(
            result["bed_type_encoded"]
            == profile["preferred_bed_type"]
        )

    # Kitchen preference
    if profile["prefer_kitchen"]:

        preference_checks.append(
            result["amenities_has_kitchen"] == 1
        )

    # Parking preference
    if profile["prefer_parking"]:

        preference_checks.append(
            result["amenities_has_parking"] == 1
        )

    # Air conditioning preference
    if profile["prefer_ac"]:

        preference_checks.append(
            result["amenities_has_ac"] == 1
        )

    # Calculate flexible preference score
    if preference_checks:

        preferences_df = pd.concat(
            preference_checks,
            axis=1
        )

        result["preference_score"] = (
            preferences_df.fillna(False)
            .mean(axis=1) * 100
        ).round(2)

    else:
        result["preference_score"] = 100.0

    # ------------------------------------------------------------
    # STORE USER PROFILE INFORMATION
    # ------------------------------------------------------------

    result["profile_id"] = profile["profile_id"]

    # Store profile requirements as model input features
    profile_feature_columns = [
        "min_accommodates",
        "min_bedrooms",
        "min_beds",
        "max_price",
        "required_room_type",
        "require_wifi",
        "preferred_property_type",
        "preferred_bed_type",
        "prefer_kitchen",
        "prefer_parking",
        "prefer_ac"
    ]

    for col in profile_feature_columns:

        value = profile[col]

        if value is None:
            value = -1

        result[col] = value

    return result


# ================================================================
# 6. APPLY ALL USER PROFILES
# ================================================================

profile_results = []

for profile in user_profiles:

    labelled_df = create_suitability_labels(
        df,
        profile
    )

    profile_results.append(labelled_df)

    suitable_count = labelled_df["suitability"].sum()

    unsuitable_count = (
        labelled_df["suitability"] == 0
    ).sum()

    print(
        f"\nProfile {profile['profile_id']} completed."
    )

    print("Suitable listings:", suitable_count)
    print("Unsuitable listings:", unsuitable_count)

    print(
        "Average preference score:",
        round(labelled_df["preference_score"].mean(), 2),
        "%"
    )


# ================================================================
# 7. COMBINE ALL PROFILE RESULTS
# ================================================================

final_df = pd.concat(
    profile_results,
    ignore_index=True
)

print("\nFinal labelled dataset shape:", final_df.shape)


# ================================================================
# 8. CHECK SUITABILITY DISTRIBUTION
# ================================================================

print("\nOverall suitability distribution:")

print(
    final_df["suitability"].value_counts()
)

print("\nSuitability percentage:")

print(
    final_df["suitability"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nSuitability by user profile:")

print(
    final_df.groupby("profile_id")["suitability"]
    .value_counts()
)

print("\nAverage preference score by profile:")

print(
    final_df.groupby("profile_id")["preference_score"]
    .mean()
    .round(2)
)


# ================================================================
# 9. VERIFY FINAL DATASET
# ================================================================

print("\n--- FINAL DATASET VERIFICATION ---")

print("Final dataset shape:", final_df.shape)

print(
    "Total missing values:",
    final_df.isnull().sum().sum()
)

print(
    "Number of user profiles:",
    final_df["profile_id"].nunique()
)

print(
    "Suitability labels:",
    sorted(final_df["suitability"].unique())
)

print("----------------------------------")


# ================================================================
# 10. SAVE LABELLED DATASET
# ================================================================

final_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nLabelled dataset saved successfully!")
print("Output file:", OUTPUT_FILE)
