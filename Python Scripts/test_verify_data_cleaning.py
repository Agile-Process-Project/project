import pandas as pd
import numpy as np
df = pd.read_csv("listings_cleaned_encoded.csv")

print("\n--- FINAL DATASET VERIFICATION ---")

print("Dataset shape:", df.shape)

print("\nCategorical encoded columns:")

for col in [
    "property_type_encoded",
    "room_type_encoded",
    "bed_type_encoded"
]:
    print(f"{col}: {col in df.columns}")

print("\nOriginal categorical columns:")

for col in [
    "property_type",
    "room_type",
    "bed_type"
]:
    print(f"{col}: {col in df.columns}")

print("\nMissing values:", df.isnull().sum().sum())

print("----------------------------------")