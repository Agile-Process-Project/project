# Cleaning, encoding and feature engineering
import pandas as pd
import numpy as np
import json

# 1. Load the dataset
df = pd.read_csv("listings_cleaned.csv")

# 2. Check if a column has more than 50% of its rows empty - if so, remove it
missing_percentages = df.isnull().mean()
cols_to_drop = missing_percentages[missing_percentages > 0.50].index.tolist()

print(f"Number of columns dropped (> 50% empty): {len(cols_to_drop)}")

if cols_to_drop:
    print("\n--- DROPPED COLUMNS DETAILS ---")
    for col in cols_to_drop:
        pct = missing_percentages[col] * 100
        print(f"• {col} ({pct:.1f}% missing)")
    print("-------------------------------\n")
    df = df.drop(columns=cols_to_drop)
else:
    print("No columns dropped (all columns have 50% or fewer missing values).\n")

# 3. Drop URL and privacy/noise columns
# =========================================================================
# WHY REMOVE THEM:
# - 'listing_url', 'host_url', 'host_thumbnail_url', and 'host_picture_url'
#   contain unique web addresses or image links for every row (high-cardinality noise).
# - 'host_name' contains personal names which act as high-cardinality noise
#   and provide no predictive value for model training while posing privacy concerns.
# =========================================================================
cols_to_remove = [
    "listing_url",
    "host_url",
    "host_name",
    "host_thumbnail_url",
    "host_picture_url"
]
for col in cols_to_remove:
    if col in df.columns:
        df = df.drop(columns=[col])
        print(f"• Dropped '{col}' column.")

# 4. Feature engineer the 'name' column
if "name" in df.columns:
    print("\n--- EXTRACTING FEATURES FROM 'name' ---")
    name_series = df["name"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (NAME) & VALUE DECISION RULES:
    # Free-text titles contain unique variations that models cannot read raw.
    # Values for new columns are decided as follows:
    #   - length: Determined by counting total characters (`.str.len()`).
    #   - word_count: Determined by splitting text by spaces and counting words.
    #   - keyword flags (luxury, location): Determined by regex searching for
    #     target vocabulary (e.g., "luxury", "central") with case-insensitivity,
    #     returning boolean 1 (match found) or 0 (no match).
    #   - exclamation / numbers: Determined by checking for `!` or digits (`\d`),
    #     returning binary 1 or 0.
    # =========================================================================

    df["name_length"] = name_series.str.len()
    df["name_word_count"] = name_series.str.split().str.len()
    df["name_has_luxury"] = name_series.str.contains(r"\bluxur(?:y|ious)|modern|spacious\b", case=False,
                                                     na=False).astype(int)
    df["name_has_location"] = name_series.str.contains(r"\bcentral|downtown|heart|minutes\b", case=False,
                                                       na=False).astype(int)
    df["name_has_exclamation"] = name_series.str.contains(r"!", na=False).astype(int)
    df["name_has_number"] = name_series.str.contains(r"\d", na=False).astype(int)

    df = df.drop(columns=["name"])
    print("• Extracted features from 'name' and dropped the raw text column.")
    print("---------------------------------------\n")

# 5. Feature engineer the 'summary' column
if "summary" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'summary' ---")
    summary_series = df["summary"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (SUMMARY) & VALUE DECISION RULES:
    # Summary paragraphs provide deep descriptive signals. Values are decided by:
    #   - summary_length: Total character count of the paragraph string.
    #   - summary_word_count: Total word count derived by splitting on whitespace.
    #   - summary_has_wifi / kitchen: Regex matching for amenity keywords
    #     ("wifi", "internet", "kitchen"), assigning binary value 1 if present
    #     and 0 if absent.
    # =========================================================================

    df["summary_length"] = summary_series.str.len()
    df["summary_word_count"] = summary_series.str.split().str.len()
    df["summary_has_wifi"] = summary_series.str.contains(r"\bwifi|internet|broadband\b", case=False, na=False).astype(
        int)
    df["summary_has_kitchen"] = summary_series.str.contains(r"\bkitchen|cooking\b", case=False, na=False).astype(int)

    df = df.drop(columns=["summary"])
    print("• Extracted features from 'summary' and dropped the raw text column.")
    print("-----------------------------------------\n")

# 6. Feature engineer the 'space' column
if "space" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'space' ---")
    space_series = df["space"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (SPACE) & VALUE DECISION RULES:
    # Physical space descriptions indicate property layout detail. Values decided by:
    #   - space_length: Total character count of the text block.
    #   - space_word_count: Total word count derived via whitespace splitting.
    #   - space_has_private / bed: Case-insensitive regex searches for layout terms
    #     ("private", "bed", "bedroom"), yielding a binary 1 or 0 flag.
    # =========================================================================

    df["space_length"] = space_series.str.len()
    df["space_word_count"] = space_series.str.split().str.len()
    df["space_has_private"] = space_series.str.contains(r"\bprivate\b", case=False, na=False).astype(int)
    df["space_has_bed"] = space_series.str.contains(r"\bbed|bedroom\b", case=False, na=False).astype(int)

    df = df.drop(columns=["space"])
    print("• Extracted features from 'space' and dropped the raw text column.")
    print("-----------------------------------------\n")

# 7. Feature engineer the 'description' column
if "description" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'description' ---")
    desc_series = df["description"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (DESCRIPTION) & VALUE DECISION RULES:
    # The description combines multiple paragraphs of text. Values are decided by:
    #   - description_length: Total character count of the combined description string.
    #   - description_word_count: Total word count derived by splitting on whitespace.
    #   - description_has_parking / transport: Case-insensitive regex searching for
    #     convenience or transit keywords ("parking", "bus", "train"), assigning
    #     binary value 1 if present and 0 if absent.
    # =========================================================================

    df["description_length"] = desc_series.str.len()
    df["description_word_count"] = desc_series.str.split().str.len()
    df["description_has_parking"] = desc_series.str.contains(r"\bparking|carpark\b", case=False, na=False).astype(int)
    df["description_has_transport"] = desc_series.str.contains(r"\bbus|train|luas|dart|station|transport\b", case=False,
                                                               na=False).astype(int)

    df = df.drop(columns=["description"])
    print("• Extracted features from 'description' and dropped the raw text column.")
    print("---------------------------------------------\n")

# 8. Feature engineer the 'neighborhood_overview' column
if "neighborhood_overview" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'neighborhood_overview' ---")
    hood_series = df["neighborhood_overview"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (NEIGHBORHOOD OVERVIEW) & VALUE DECISION RULES:
    # Neighborhood paragraphs describe local surroundings. Values are decided by:
    #   - neighborhood_overview_length: Total character count of the overview string.
    #   - neighborhood_overview_word_count: Total word count derived by splitting on whitespace.
    #   - neighborhood_overview_has_park: Case-insensitive regex search for park/nature
    #     keywords ("park", "garden", "canal", "beach"), assigning binary 1 or 0.
    #   - neighborhood_overview_has_restaurant: Case-insensitive regex search for
    #     dining keywords ("restaurant", "pub", "cafe", "eatery"), assigning binary 1 or 0.
    # =========================================================================

    df["neighborhood_overview_length"] = hood_series.str.len()
    df["neighborhood_overview_word_count"] = hood_series.str.split().str.len()
    df["neighborhood_overview_has_park"] = hood_series.str.contains(r"\bpark|garden|canal|beach\b", case=False,
                                                                    na=False).astype(int)
    df["neighborhood_overview_has_restaurant"] = hood_series.str.contains(r"\brestaurant|pub|cafe|eatery|bar\b",
                                                                          case=False, na=False).astype(int)

    df = df.drop(columns=["neighborhood_overview"])
    print("• Extracted features from 'neighborhood_overview' and dropped the raw text column.")
    print("---------------------------------------------------------------------\n")

# 9. Feature engineer the 'transit' column
if "transit" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'transit' ---")
    transit_series = df["transit"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (TRANSIT) & VALUE DECISION RULES:
    # Transit descriptions detail how accessible a location is via public transport.
    # Values are decided as follows:
    #   - transit_length: Total character count of the transit description string.
    #   - transit_word_count: Total word count derived by splitting on whitespace.
    #   - transit_has_bus: Case-insensitive regex search for bus mentions ("bus"),
    #     assigning binary value 1 if present and 0 if absent.
    #   - transit_has_train_tram: Case-insensitive regex search for rail/tram transit
    #     keywords ("train", "dart", "luas", "station"), assigning binary value 1 if
    #     present and 0 if absent.
    # =========================================================================

    df["transit_length"] = transit_series.str.len()
    df["transit_word_count"] = transit_series.str.split().str.len()
    df["transit_has_bus"] = transit_series.str.contains(r"\bbus\b", case=False, na=False).astype(int)
    df["transit_has_train_tram"] = transit_series.str.contains(r"\btrain|dart|luas|station\b", case=False,
                                                               na=False).astype(int)

    df = df.drop(columns=["transit"])
    print("• Extracted features from 'transit' and dropped the raw text column.")
    print("-----------------------------------------------------\n")

# 10. Feature engineer the 'access' column
if "access" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'access' ---")
    access_series = df["access"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (ACCESS) & VALUE DECISION RULES:
    # Access descriptions detail what areas guests can enter or use.
    # Values are decided as follows:
    #   - access_length: Total character count of the access description string.
    #   - access_word_count: Total word count derived by splitting on whitespace.
    #   - access_has_entire: Case-insensitive regex search for private/entire place
    #     terms ("entire", "private"), assigning binary value 1 if present and 0 if absent.
    #   - access_has_garden: Case-insensitive regex search for outdoor areas
    #     ("garden", "balcony", "patio"), assigning binary value 1 if present and 0 if absent.
    # =========================================================================

    df["access_length"] = access_series.str.len()
    df["access_word_count"] = access_series.str.split().str.len()
    df["access_has_entire"] = access_series.str.contains(r"\bentire|private\b", case=False, na=False).astype(int)
    df["access_has_garden"] = access_series.str.contains(r"\bgarden|balcony|patio\b", case=False, na=False).astype(int)

    df = df.drop(columns=["access"])
    print("• Extracted features from 'access' and dropped the raw text column.")
    print("--------------------------------------------------\n")

# 11. Feature engineer the 'interaction' column
if "interaction" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'interaction' ---")
    interaction_series = df["interaction"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (INTERACTION) & VALUE DECISION RULES:
    # Interaction descriptions detail how a host communicates or assists guests.
    # Values are decided as follows:
    #   - interaction_length: Total character count of the interaction string.
    #   - interaction_word_count: Total word count derived by splitting on whitespace.
    #   - interaction_has_onsite: Case-insensitive regex search for on-site/premises
    #     terms ("premises", "live", "onsite"), assigning binary value 1 if present and 0 if absent.
    #   - interaction_has_local_tips: Case-insensitive regex search for guidance
    #     keywords ("tip", "advice", "recommend", "guide"), assigning binary value 1 if present and 0 if absent.
    # =========================================================================

    df["interaction_length"] = interaction_series.str.len()
    df["interaction_word_count"] = interaction_series.str.split().str.len()
    df["interaction_has_onsite"] = interaction_series.str.contains(r"\bpremises|live|onsite\b", case=False,
                                                                   na=False).astype(int)
    df["interaction_has_local_tips"] = interaction_series.str.contains(r"\btip|advice|recommend|guide\b", case=False,
                                                                       na=False).astype(int)

    df = df.drop(columns=["interaction"])
    print("• Extracted features from 'interaction' and dropped the raw text column.")
    print("------------------------------------------------------\n")

# 12. Feature engineer the 'house_rules' column
if "house_rules" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'house_rules' ---")
    rules_series = df["house_rules"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (HOUSE RULES) & VALUE DECISION RULES:
    # House rules outline restrictions, policies, and expectations for guests.
    # Values are decided as follows:
    #   - house_rules_length: Total character count of the house rules string.
    #   - house_rules_word_count: Total word count derived by splitting on whitespace.
    #   - house_rules_has_smoking: Case-insensitive regex search for smoking restrictions
    #     or allowances ("smoke", "smoking"), assigning binary value 1 if present and 0 if absent.
    #   - house_rules_has_pets: Case-insensitive regex search for pet policies
    #     ("pet", "pets", "dog", "cat"), assigning binary value 1 if present and 0 if absent.
    # =========================================================================

    df["house_rules_length"] = rules_series.str.len()
    df["house_rules_word_count"] = rules_series.str.split().str.len()
    df["house_rules_has_smoking"] = rules_series.str.contains(r"\bsmoke|smoking\b", case=False, na=False).astype(int)
    df["house_rules_has_pets"] = rules_series.str.contains(r"\bpet|pets|dog|cat\b", case=False, na=False).astype(int)

    df = df.drop(columns=["house_rules"])
    print("• Extracted features from 'house_rules' and dropped the raw text column.")
    print("-------------------------------------------------------\n")

# 13. Feature engineer the 'host_since' column
if "host_since" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'host_since' ---")

    # =========================================================================
    # FEATURE ENGINEERING (HOST SINCE) & VALUE DECISION RULES:
    # 'host_since' contains registration dates. Raw dates cannot be modeled directly.
    # Values are decided as follows:
    #   - Parsing: Converted from string format to pandas datetime objects.
    #   - host_tenure_years: Calculated by finding the difference between a
    #     reference date and 'host_since', divided by 365.25.
    #   - Raw date column is then dropped.
    # =========================================================================

    host_dates = pd.to_datetime(df["host_since"], format="%d/%m/%Y", errors="coerce")
    reference_date = pd.Timestamp("2026-01-01")

    df["host_tenure_years"] = (reference_date - host_dates).dt.days / 365.25
    df = df.drop(columns=["host_since"])
    print("• Extracted 'host_tenure_years' from 'host_since' and dropped the raw date column.")
    print("---------------------------------------------------------\n")

# 14. Feature engineer the 'host_location' column
if "host_location" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'host_location' ---")
    loc_series = df["host_location"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (HOST LOCATION) & VALUE DECISION RULES:
    # Host location free-text indicates where the host resides.
    # Values are decided as follows:
    #   - host_is_local: Case-insensitive regex search for local region indicators
    #     ("Dublin" or "Ireland"), assigning binary 1 if local and 0 if remote.
    #   - Raw host_location column is then dropped.
    # =========================================================================

    df["host_is_local"] = loc_series.str.contains(r"Dublin|Ireland", case=False, na=False).astype(int)
    df = df.drop(columns=["host_location"])
    print("• Extracted 'host_is_local' from 'host_location' and dropped the raw text column.")
    print("---------------------------------------------------------\n")

# 15. Feature engineer the 'host_about' column
if "host_about" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'host_about' ---")
    about_series = df["host_about"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (HOST ABOUT) & VALUE DECISION RULES:
    # Host bio paragraphs describe the host's background.
    # Values are decided as follows:
    #   - host_about_length: Total character count of the host bio string.
    #   - host_about_word_count: Total word count derived by splitting on whitespace.
    #   - host_about_has_travel: Case-insensitive regex search for travel interests.
    #   - Raw host_about column is then dropped.
    # =========================================================================

    df["host_about_length"] = about_series.str.len()
    df["host_about_word_count"] = about_series.str.split().str.len()
    df["host_about_has_travel"] = about_series.str.contains(r"\btravel|explore|trip\b", case=False, na=False).astype(
        int)

    df = df.drop(columns=["host_about"])
    print("• Extracted features from 'host_about' and dropped the raw text column.")
    print("------------------------------------------------------\n")

# 16. Feature engineer / encode the 'host_response_time' column
if "host_response_time" in df.columns:
    print("--- ENCODING 'host_response_time' ---")

    # =========================================================================
    # FEATURE ENGINEERING (HOST RESPONSE TIME) & VALUE DECISION RULES:
    # Categorical speed ratings converted to an ordinal numeric scale:
    #   - "within an hour" -> 3 (fastest)
    #   - "within a few hours" -> 2
    #   - "within a day" -> 1
    #   - "a few days or more" -> 0 (slowest)
    #   - Missing values (NaN) mapped to -1 to preserve missingness.
    # =========================================================================

    response_mapping = {
        "within an hour": 3,
        "within a few hours": 2,
        "within a day": 1,
        "a few days or more": 0
    }

    df["host_response_time_mapped"] = df["host_response_time"].map(response_mapping).fillna(-1).astype(int)
    df = df.drop(columns=["host_response_time"])
    print("• Ordinally encoded 'host_response_time' to 'host_response_time_mapped' and dropped raw column.")
    print("-------------------------------------------------------------\n")

# 17. Feature engineer the 'host_verifications' column
if "host_verifications" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'host_verifications' ---")
    ver_series = df["host_verifications"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (HOST VERIFICATIONS) & VALUE DECISION RULES:
    # Host verifications contain string representations of lists (e.g., ['email', 'phone']).
    # Values are decided as follows:
    #   - host_verifications_count: Count of completed verification methods.
    #   - host_verified_email / phone / id: Binary flags (1/0) indicating specific high-trust types.
    #   - Raw host_verifications column is then dropped.
    # =========================================================================

    df["host_verifications_count"] = ver_series.apply(lambda x: len(
        [v for v in x.replace("[", "").replace("]", "").replace("'", "").replace('"', "").split(",") if
         v.strip()]) if x.strip() else 0)
    df["host_verified_email"] = ver_series.str.contains(r"email", case=False, na=False).astype(int)
    df["host_verified_phone"] = ver_series.str.contains(r"phone", case=False, na=False).astype(int)
    df["host_verified_id"] = ver_series.str.contains(r"jumio|identity|government", case=False, na=False).astype(int)

    df = df.drop(columns=["host_verifications"])
    print("• Extracted verification metrics and flags from 'host_verifications' and dropped raw column.")
    print("-----------------------------------------------------------\n")

# 18. Binary encode the 'host_has_profile_pic' column
if "host_has_profile_pic" in df.columns:
    print("--- ENCODING 'host_has_profile_pic' ---")

    # =========================================================================
    # ENCODING (HOST HAS PROFILE PIC) & VALUE DECISION RULES:
    # Boolean or string indicators ('t'/'f', True/False) are mapped to numeric binary
    # 1 (profile picture present) or 0 (absent/missing), filling any NaNs with 0.
    # =========================================================================

    df["host_has_profile_pic"] = df["host_has_profile_pic"].replace({"t": 1, "f": 0, True: 1, False: 0}).fillna(
        0).astype(int)
    print("• Converted 'host_has_profile_pic' to binary integer (1/0).")
    print("-----------------------------------------------------\n")

# 19. Binary encode the 'host_identity_verified' column
if "host_identity_verified" in df.columns:
    print("--- ENCODING 'host_identity_verified' ---")

    # =========================================================================
    # ENCODING (HOST IDENTITY VERIFIED) & VALUE DECISION RULES:
    # Boolean or string indicators ('t'/'f', True/False) are mapped to numeric binary
    # 1 (identity verified) or 0 (unverified/missing), filling any NaNs with 0.
    # =========================================================================

    df["host_identity_verified"] = df["host_identity_verified"].replace({"t": 1, "f": 0, True: 1, False: 0}).fillna(
        0).astype(int)
    print("• Converted 'host_identity_verified' to binary integer (1/0).")
    print("---------------------------------------------------------\n")

# 20. Feature engineer the 'street' column
if "street" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'street' ---")
    street_series = df["street"].fillna("").astype(str)

    # =========================================================================
    # FEATURE ENGINEERING (STREET) & VALUE DECISION RULES:
    # Street addresses contain location strings. Raw text causes high-cardinality noise
    # and privacy concerns. Values are decided as follows:
    #   - street_length: Character count of the address string.
    #   - street_word_count: Total word count derived by splitting on whitespace.
    #   - street_has_major_suffix: Binary flag (1/0) checking for common thoroughfare
    #     keywords ("street", "road", "avenue", "lane", "dublin").
    #   - Raw street column is then dropped.
    # =========================================================================

    df["street_length"] = street_series.str.len()
    df["street_word_count"] = street_series.str.split().str.len()
    df["street_has_major_suffix"] = street_series.str.contains(r"\bstreet|road|avenue|lane|dublin\b", case=False,
                                                               na=False).astype(int)

    df = df.drop(columns=["street"])
    print("• Extracted features from 'street' and dropped the raw text column.")
    print("--------------------------------------------------\n")

# 21. Frequency (Count) encode the 'neighbourhood' column
if "neighbourhood" in df.columns:
    print("--- ENCODING 'neighbourhood' (FREQUENCY ENCODING) ---")
    df["neighbourhood"] = df["neighbourhood"].fillna("Unknown").astype(str).str.strip()
    neighborhood_counts = df["neighbourhood"].value_counts()
    df["neighbourhood_frequency"] = df["neighbourhood"].map(neighborhood_counts)
    df = df.drop(columns=["neighbourhood"])
    print("• Frequency encoded 'neighbourhood' to 'neighbourhood_frequency' and dropped raw column.")
    print("--------------------------------------------------\n")

# 22. Frequency (Count) encode the 'city' column
if "city" in df.columns:
    print("--- ENCODING 'city' (FREQUENCY ENCODING) ---")
    df["city"] = df["city"].fillna("Unknown").astype(str).str.strip()
    city_counts = df["city"].value_counts()
    df["city_frequency"] = df["city"].map(city_counts)
    df = df.drop(columns=["city"])
    print("• Frequency encoded 'city' to 'city_frequency' and dropped raw column.")
    print("--------------------------------------------------\n")

# 23. Frequency (Count) encode the 'state' column
if "state" in df.columns:
    print("--- ENCODING 'state' (FREQUENCY ENCODING) ---")
    df["state"] = df["state"].fillna("Unknown").astype(str).str.strip()
    state_counts = df["state"].value_counts()
    df["state_frequency"] = df["state"].map(state_counts)
    df = df.drop(columns=["state"])
    print("• Frequency encoded 'state' to 'state_frequency' and dropped raw column.")
    print("--------------------------------------------------\n")

# 24. Frequency (Count) encode the 'market' column
if "market" in df.columns:
    print("--- ENCODING 'market' (FREQUENCY ENCODING) ---")
    df["market"] = df["market"].fillna("Unknown").astype(str).str.strip()
    market_counts = df["market"].value_counts()
    df["market_frequency"] = df["market"].map(market_counts)
    df = df.drop(columns=["market"])
    print("• Frequency encoded 'market' to 'market_frequency' and dropped raw column.")
    print("--------------------------------------------------\n")

# 25. Frequency (Count) encode the 'smart_location' column
if "smart_location" in df.columns:
    print("--- ENCODING 'smart_location' (FREQUENCY ENCODING) ---")
    df["smart_location"] = df["smart_location"].fillna("Unknown").astype(str).str.strip()
    smart_loc_counts = df["smart_location"].value_counts()
    df["smart_location_frequency"] = df["smart_location"].map(smart_loc_counts)
    df = df.drop(columns=["smart_location"])
    print("• Frequency encoded 'smart_location' to 'smart_location_frequency' and dropped raw column.")
    print("--------------------------------------------------\n")

# 26. Clean and impute the 'latitude' column using the MEDIAN
if "latitude" in df.columns:
    print("--- CLEANING 'latitude' ---")
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    lat_median = df["latitude"].median()
    df["latitude"] = df["latitude"].fillna(lat_median)
    print(f"• Cleaned 'latitude' column (converted to numeric, missing values filled with median: {lat_median:.4f}).")
    print("--------------------------------------------------\n")

# 27. Clean and impute the 'longitude' column using the MEDIAN
if "longitude" in df.columns:
    print("--- CLEANING 'longitude' ---")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    lon_median = df["longitude"].median()
    df["longitude"] = df["longitude"].fillna(lon_median)
    print(f"• Cleaned 'longitude' column (converted to numeric, missing values filled with median: {lon_median:.4f}).")
    print("--------------------------------------------------\n")

# 28. Binary encode the 'is_location_exact' column
if "is_location_exact" in df.columns:
    print("--- ENCODING 'is_location_exact' ---")
    df["is_location_exact"] = df["is_location_exact"].replace({"t": 1, "f": 0, True: 1, False: 0}).fillna(0).astype(int)
    print("• Converted 'is_location_exact' to binary integer (1/0).")
    print("-----------------------------------------------------\n")

# 29. Label encode the 'property_type' column
if "property_type" in df.columns:
    print("--- ENCODING 'property_type' (LABEL ENCODING) ---")

    df["property_type"] = (
        df["property_type"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    categories = sorted(df["property_type"].unique())

    property_type_mapping = {
        category: index + 1
        for index, category in enumerate(categories)
    }

    df["property_type_encoded"] = (
        df["property_type"]
        .map(property_type_mapping)
        .astype(int)
    )

    print("Property type encoding:")
    print(property_type_mapping)

    df.drop(columns=["property_type"], inplace=True)

    print("--------------------------------------------------\n")

# 30. Label encode the 'room_type' column
if "room_type" in df.columns:
    print("--- ENCODING 'room_type' (LABEL ENCODING) ---")

    df["room_type"] = (
        df["room_type"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    categories = sorted(df["room_type"].unique())

    room_type_mapping = {
        category: index + 1
        for index, category in enumerate(categories)
    }

    df["room_type_encoded"] = (
        df["room_type"]
        .map(room_type_mapping)
        .astype(int)
    )

    print("Room type encoding:")
    print(room_type_mapping)

    df.drop(columns=["room_type"], inplace=True)

    print("--------------------------------------------------\n")

# 31. Clean and impute the 'accommodates' column using the MEDIAN
if "accommodates" in df.columns:
    print("--- CLEANING 'accommodates' ---")
    df["accommodates"] = pd.to_numeric(df["accommodates"], errors="coerce")
    acc_median = df["accommodates"].median()
    df["accommodates"] = df["accommodates"].fillna(acc_median).astype(int)
    print(
        f"• Cleaned 'accommodates' column (converted to numeric, missing values filled with median: {acc_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")

# 32. Clean and impute the 'bathrooms' column using the MEDIAN (Float)
if "bathrooms" in df.columns:
    print("--- CLEANING 'bathrooms' ---")
    df["bathrooms"] = pd.to_numeric(df["bathrooms"], errors="coerce")
    bath_median = df["bathrooms"].median()
    df["bathrooms"] = df["bathrooms"].fillna(bath_median)
    print(
        f"• Cleaned 'bathrooms' column (converted to numeric float, missing values filled with median: {bath_median:.1f}).")
    print("--------------------------------------------------\n")

# 33. Clean and impute the 'bedrooms' column using the MEDIAN
if "bedrooms" in df.columns:
    print("--- CLEANING 'bedrooms' ---")
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce")
    bed_median = df["bedrooms"].median()
    df["bedrooms"] = df["bedrooms"].fillna(bed_median).astype(int)
    print(
        f"• Cleaned 'bedrooms' column (converted to numeric, missing values filled with median: {bed_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")

# 34. Label encode the 'bed_type' column
if "bed_type" in df.columns:
    print("--- ENCODING 'bed_type' (LABEL ENCODING) ---")

    df["bed_type"] = (
        df["bed_type"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

    categories = sorted(df["bed_type"].unique())

    bed_type_mapping = {
        category: index + 1
        for index, category in enumerate(categories)
    }

    df["bed_type_encoded"] = (
        df["bed_type"]
        .map(bed_type_mapping)
        .astype(int)
    )

    print("Bed type encoding:")
    print(bed_type_mapping)

    df.drop(columns=["bed_type"], inplace=True)

    print("--------------------------------------------------\n")


# Save categorical mappings to JSON
category_mappings = {
    "property_type": property_type_mapping,
    "room_type": room_type_mapping,
    "bed_type": bed_type_mapping
}

with open("category_mappings.json", "w", encoding="utf-8") as file:
    json.dump(category_mappings, file, indent=4)

print("Category mappings saved to category_mappings.json")

# 35. Feature engineer the 'amenities' column
if "amenities" in df.columns:
    print("--- EXTRACTING FEATURES FROM 'amenities' ---")
    amenities_series = df["amenities"].fillna("").astype(str)
    cleaned_amenities = amenities_series.str.replace(r"[{}\[\]\"]", "", regex=True)
    df["amenities_count"] = cleaned_amenities.apply(
        lambda x: len([a for a in x.split(",") if a.strip()]) if x.strip() else 0)
    df["amenities_has_wifi"] = cleaned_amenities.str.contains(r"\bwifi|internet\b", case=False, na=False).astype(int)
    df["amenities_has_kitchen"] = cleaned_amenities.str.contains(r"\bkitchen\b", case=False, na=False).astype(int)
    df["amenities_has_parking"] = cleaned_amenities.str.contains(r"\bparking\b", case=False, na=False).astype(int)
    df["amenities_has_ac"] = cleaned_amenities.str.contains(r"air conditioning|ac", case=False, na=False).astype(int)
    df = df.drop(columns=["amenities"])
    print("• Extracted feature counts and flags from 'amenities' and dropped the raw text column.")
    print("------------------------------------------------------\n")

# 36. Clean, convert, and impute the 'price' column using the MEDIAN
if "price" in df.columns:
    print("--- CLEANING 'price' ---")
    df["price"] = (
        df["price"]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    price_median = df["price"].median()
    df["price"] = df["price"].fillna(price_median)
    print(f"• Cleaned 'price' column (converted to float, missing values filled with median: ${price_median:.2f}).")
    print("--------------------------------------------------\n")

# 37. Clean, convert, and impute the 'security_deposit' column using the MEDIAN
if "security_deposit" in df.columns:
    print("--- CLEANING 'security_deposit' ---")
    df["security_deposit"] = (
        df["security_deposit"]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["security_deposit"] = pd.to_numeric(df["security_deposit"], errors="coerce")
    deposit_median = df["security_deposit"].median()
    df["security_deposit"] = df["security_deposit"].fillna(deposit_median)
    print(
        f"• Cleaned 'security_deposit' column (converted to float, missing values filled with median: ${deposit_median:.2f}).")
    print("--------------------------------------------------\n")

# 38. Clean, convert, and impute the 'cleaning_fee' column using the MEDIAN
if "cleaning_fee" in df.columns:
    print("--- CLEANING 'cleaning_fee' ---")
    df["cleaning_fee"] = (
        df["cleaning_fee"]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["cleaning_fee"] = pd.to_numeric(df["cleaning_fee"], errors="coerce")
    fee_median = df["cleaning_fee"].median()
    df["cleaning_fee"] = df["cleaning_fee"].fillna(fee_median)
    print(
        f"• Cleaned 'cleaning_fee' column (converted to float, missing values filled with median: ${fee_median:.2f}).")
    print("--------------------------------------------------\n")

# 39. Clean, convert, and impute the 'guests_included' column using the MEDIAN
if "guests_included" in df.columns:
    print("--- CLEANING 'guests_included' ---")
    df["guests_included"] = pd.to_numeric(df["guests_included"], errors="coerce")
    guests_median = df["guests_included"].median()
    df["guests_included"] = df["guests_included"].fillna(guests_median).astype(int)
    print(
        f"• Cleaned 'guests_included' column (converted to numeric, missing values filled with median: {guests_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")


# 41. Clean, convert, and impute the 'extra_people' column using the MEDIAN
if "extra_people" in df.columns:
    print("--- CLEANING 'extra_people' ---")
    df["extra_people"] = (
        df["extra_people"]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["extra_people"] = pd.to_numeric(df["extra_people"], errors="coerce")
    extra_median = df["extra_people"].median()
    df["extra_people"] = df["extra_people"].fillna(extra_median)
    print(
        f"• Cleaned 'extra_people' column (converted to float, missing values filled with median: ${extra_median:.2f}).")
    print("--------------------------------------------------\n")

# 42. Clean, convert, cap outliers, and impute the 'minimum_nights' column
if "minimum_nights" in df.columns:
    print("--- CLEANING 'minimum_nights' ---")
    df["minimum_nights"] = pd.to_numeric(df["minimum_nights"], errors="coerce")
    df["minimum_nights"] = df["minimum_nights"].clip(upper=30)
    min_nights_median = df["minimum_nights"].median()
    df["minimum_nights"] = df["minimum_nights"].fillna(min_nights_median).astype(int)
    print(
        f"• Cleaned 'minimum_nights' column (capped at 30, missing values filled with median: {min_nights_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")

# 43. Clean, convert, cap outliers, and impute the 'maximum_nights' column
if "maximum_nights" in df.columns:
    print("--- CLEANING 'maximum_nights' ---")
    df["maximum_nights"] = pd.to_numeric(df["maximum_nights"], errors="coerce")
    df["maximum_nights"] = df["maximum_nights"].clip(upper=730)
    max_nights_median = df["maximum_nights"].median()
    df["maximum_nights"] = df["maximum_nights"].fillna(max_nights_median).astype(int)
    print(
        f"• Cleaned 'maximum_nights' column (capped at 730, missing values filled with median: {max_nights_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")

# 44. Clean, convert, clip bounds, and impute the 'availability_365' column
if "availability_365" in df.columns:
    print("--- CLEANING 'availability_365' ---")
    df["availability_365"] = pd.to_numeric(df["availability_365"], errors="coerce")
    df["availability_365"] = df["availability_365"].clip(lower=0, upper=365)
    avail_median = df["availability_365"].median()
    df["availability_365"] = df["availability_365"].fillna(avail_median).astype(int)
    print(
        f"• Cleaned 'availability_365' column (clipped 0-365, missing values filled with median: {avail_median:.0f}, cast to int).")
    print("--------------------------------------------------\n")

# 45. Convert remaining specific currency, rate, and response rate columns
print("--- CONVERTING REMAINING CURRENCY AND RATE COLUMNS ---")
target_currency_cols = [
    "weekly_price",
    "monthly_price"
]
for col in target_currency_cols:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype("string")
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")
        print(f"• Converted '{col}' to float.")

if "host_response_rate" in df.columns:
    df["host_response_rate"] = (
        df["host_response_rate"]
        .astype("string")
        .str.replace("%", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["host_response_rate"] = pd.to_numeric(df["host_response_rate"], errors="coerce") / 100.0
    print("• Converted 'host_response_rate' to float (0.0 - 1.0).")

for count_col in ["host_listings_count", "host_total_listings_count"]:
    if count_col in df.columns:
        df[count_col] = pd.to_numeric(df[count_col], errors="coerce")
        print(f"• Converted '{count_col}' to numeric format.")

print("-------------------------------------------\n")

# 46. Impute missing numerical values
print("--- IMPUTING MISSING NUMERICAL VALUES ---")
numeric_cols = df.select_dtypes(include=['number']).columns
for col in numeric_cols:
    if col != "id" and df[col].isnull().sum() > 0:
        if col in ["price", "weekly_price", "monthly_price", "security_deposit", "cleaning_fee", "extra_people",
                   "minimum_nights", "maximum_nights", "availability_365", "host_listings_count",
                   "host_total_listings_count"]:
            fill_value = df[col].median()
            method_name = "median"
        else:
            fill_value = df[col].mean()
            method_name = "mean"

        df[col] = df[col].fillna(fill_value)
        print(f"• Imputed missing values in '{col}' using the {method_name}: {fill_value:.2f}")

print("-----------------------------------------\n")


# 47. Detect and remove outliers using Z-scores

print("--- DETECTING OUTLIERS USING Z-SCORES ---")

outlier_columns = [
    "price",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "beds",
    "minimum_nights",
    "maximum_nights",
    "host_listings_count",
    "host_total_listings_count"
]

# Keep only columns that exist in the dataset
outlier_columns = [
    col for col in outlier_columns if col in df.columns
]

# Store the original number of rows
original_rows = len(df)

# Create a mask to identify rows containing outliers
outlier_mask = pd.Series(False, index=df.index)

# Calculate Z-scores for each selected column
for column in outlier_columns:

    values = pd.to_numeric(df[column], errors="coerce")

    mean_value = values.mean()
    std_value = values.std()

    # Avoid division by zero if all values are identical
    if pd.isna(std_value) or std_value == 0:
        print(f"{column}: Skipped (standard deviation is zero or unavailable).")
        continue

    z_scores = (values - mean_value) / std_value

    # Identify values with an absolute Z-score greater than 3
    column_outliers = z_scores.abs() > 3

    outlier_count = column_outliers.sum()

    print(f"{column}: {outlier_count} outliers detected.")

    # Add identified outliers to the overall removal mask
    outlier_mask = outlier_mask | column_outliers.fillna(False)

# Count the total number of unique rows containing outliers
total_outlier_rows = outlier_mask.sum()

# Remove rows containing an outlier in any selected column
df = df.loc[~outlier_mask].copy()

# Display removal summary
removed_rows = original_rows - len(df)

print("\n--- OUTLIER REMOVAL SUMMARY ---")
print(f"Original rows: {original_rows}")
print(f"Rows containing outliers: {total_outlier_rows}")
print(f"Rows removed: {removed_rows}")
print(f"Remaining rows: {len(df)}")
print("--------------------------------\n")

# 48. Check each row and compare them to see if they are duplicates - ignoring the id column
cols_to_check = [col for col in df.columns if col != "id"]

duplicate_mask = df.duplicated(subset=cols_to_check, keep="first")
dropped_rows = df[duplicate_mask]

print(f"Number of duplicate rows found (ignoring 'id'): {len(dropped_rows)}")

if not dropped_rows.empty:
    print("\n--- DROPPED ROWS ---")
    print(dropped_rows)
    print("--------------------\n")

# Drop the duplicate rows
df_cleaned = df.drop_duplicates(subset=cols_to_check, keep="first").copy()

# 49. Save the processed dataset
df_cleaned.to_csv("listings_cleaned_encoded.csv", index=False)
print("Processed dataset saved successfully to 'listings_deduplicated.csv'!")
print("Final dataset shape:", df_cleaned.shape)
print("Total missing values:", df_cleaned.isnull().sum().sum())