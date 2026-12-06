import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

df = pd.read_csv("listings_cleaned_encoded.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# STEP 2: IDENTIFY CONSTANT COLUMNS
# ==========================================

constant_columns = []

for column in df.columns:
    if df[column].nunique() <= 1:
        constant_columns.append(column)

print("\nConstant columns:")
print(constant_columns)

print("\nNumber of constant columns:")
print(len(constant_columns))


# ==========================================
# STEP 3: CORRELATION ANALYSIS
# ==========================================

numerical_df = df.select_dtypes(include=["int64", "float64"])

correlation_matrix = numerical_df.corr(method="pearson")

threshold = 0.85

high_correlations = []

for i in range(len(correlation_matrix.columns)):
    for j in range(i + 1, len(correlation_matrix.columns)):

        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) >= threshold:
            high_correlations.append({
                "Feature 1": correlation_matrix.columns[i],
                "Feature 2": correlation_matrix.columns[j],
                "Correlation": round(correlation, 3)
            })

correlation_df = pd.DataFrame(high_correlations)

print("\nHighly correlated feature pairs:")
if not correlation_df.empty:
    print(correlation_df.to_string(index=False))
else:
    print("No highly correlated feature pairs found.")

print("\nNumber of highly correlated pairs:")
print(len(correlation_df))

# ==========================================
# STEP 4: REMOVE REDUNDANT FEATURES
# ==========================================

columns_to_remove = [
    "host_listings_count",

    "name_length",
    "name_word_count",

    "summary_length",
    "summary_word_count",

    "space_length",
    "space_word_count",

    "description_length",
    "description_word_count",

    "neighborhood_overview_length",
    "neighborhood_overview_word_count",

    "transit_length",
    "transit_word_count",

    "access_length",
    "access_word_count",

    "interaction_length",
    "interaction_word_count",

    "house_rules_length",
    "house_rules_word_count",

    "host_about_length",
    "host_about_word_count",

    "street_length",
    "street_word_count",

    "smart_location_frequency"
]

# Remove selected columns
df_reduced = df.drop(columns=columns_to_remove)

print("\nFEATURE REDUCTION RESULTS")
print("Original dataset shape:", df.shape)
print("Reduced dataset shape:", df_reduced.shape)
print("Columns removed:", len(columns_to_remove))
print("Columns remaining:", len(df_reduced.columns))

print("\nRemaining columns:")
print(df_reduced.columns.tolist())


# ==========================================
# STEP 5: SELECT FINAL CLUSTERING FEATURES
# ==========================================

clustering_features = [
    # Capacity
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",

    # Location
    "latitude",
    "longitude",

    # Price
    "price",
    "cleaning_fee",
    "extra_people",
    "security_deposit",

    # Availability
    "availability_365",

    # Amenities
    "amenities_count",
    "amenities_has_wifi",
    "amenities_has_kitchen",
    "amenities_has_parking",
    "amenities_has_ac",

    # Property characteristics
    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded"
]

# Create clustering dataset
X = df_reduced[clustering_features].copy()

print("\nFINAL CLUSTERING FEATURES")
print("Number of features:", len(clustering_features))
print("Clustering dataset shape:", X.shape)

print("\nSelected features:")
print(clustering_features)

# Check missing values
print("\nMissing values:", X.isnull().sum().sum())

# Check data types
print("\nFeature data types:")
print(X.dtypes)

# ==========================================
# STEP 6: PREPROCESS FEATURES FOR K-MEANS
# ==========================================

# Continuous numerical features
numerical_features = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "latitude",
    "longitude",
    "price",
    "cleaning_fee",
    "extra_people",
    "security_deposit",
    "availability_365",
    "amenities_count"
]

# Nominal categorical features
categorical_features = [
    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded"
]

# Binary features
binary_features = [
    "amenities_has_wifi",
    "amenities_has_kitchen",
    "amenities_has_parking",
    "amenities_has_ac"
]

# Apply appropriate preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("numerical", StandardScaler(), numerical_features),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("binary", "passthrough", binary_features)
    ]
)

# Transform the data
X_scaled = preprocessor.fit_transform(X)

print("\nPREPROCESSING RESULTS")
print("Original feature shape:", X.shape)
print("Processed feature shape:", X_scaled.shape)
print("Missing values:", np.isnan(X_scaled).sum())

# ==========================================
# STEP 7: FIND OPTIMAL NUMBER OF CLUSTERS
# ==========================================
inertia_values = []
silhouette_scores = []

k_values = range(2, 11)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_scaled)

    inertia_values.append(kmeans.inertia_)

    score = silhouette_score(X_scaled, cluster_labels)
    silhouette_scores.append(score)

    print(
        f"K = {k}, "
        f"Inertia = {kmeans.inertia_:.2f}, "
        f"Silhouette Score = {score:.4f}"
    )

# Plot Elbow Method
plt.figure(figsize=(8, 5))
plt.plot(k_values, inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("Elbow Method for Optimal K")
plt.xticks(k_values)
plt.grid(True)
plt.show()

# Plot Silhouette Scores
plt.figure(figsize=(8, 5))
plt.plot(k_values, silhouette_scores, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score for Different K Values")
plt.xticks(k_values)
plt.grid(True)
plt.show()

# STEP 8: FINAL K-MEANS CLUSTERING

# Create final K-Means model
final_kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

# Assign cluster labels
cluster_labels = final_kmeans.fit_predict(X_scaled)

# Add cluster labels to the reduced dataset
df_reduced["cluster"] = cluster_labels

# Display cluster distribution
print("\nFINAL CLUSTER DISTRIBUTION")
print(df_reduced["cluster"].value_counts().sort_index())

# Display cluster percentages
print("\nCLUSTER PERCENTAGES")
print(
    (df_reduced["cluster"].value_counts(normalize=True)
     .sort_index() * 100).round(2)
)

# Save clustered dataset
df_reduced.to_csv("listings_clustered.csv", index=False)

print("\nClustered dataset saved successfully!")

# STEP 9: CLUSTER ANALYSIS

profile_features = [
    "accommodates",
    "bedrooms",
    "beds",
    "bathrooms",
    "price",
    "cleaning_fee",
    "availability_365",
    "amenities_count"
]

cluster_profile = df_reduced.groupby("cluster")[
    profile_features
].mean().round(2)

# Display all cluster profile features

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

print("\nCLUSTER PROFILES")
print(cluster_profile.to_string())