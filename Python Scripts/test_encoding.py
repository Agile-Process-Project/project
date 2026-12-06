import pandas as pd

data = pd.read_csv("listings_cleaned_encoded.csv")

print("--- PROPERTY TYPE ENCODING ---")
print(data[["property_type", "property_type_encoded"]].drop_duplicates().sort_values("property_type_encoded"))

print("\n--- ROOM TYPE ENCODING ---")
print(data[["room_type", "room_type_encoded"]].drop_duplicates().sort_values("room_type_encoded"))

print("\n--- BED TYPE ENCODING ---")
print(data[["bed_type", "bed_type_encoded"]].drop_duplicates().sort_values("bed_type_encoded"))