WITH source AS (
    SELECT *,
        REPLACE(REPLACE(TRIM(monthly_price), '$', ''), ',', '')
            AS monthly_amount
    FROM listings_cleaned
)
INSERT INTO accommodation (
    source_listing_id,
    property_name,
    address,
    locality,
    neighbourhood,
    property_type,
    room_type,
    bedrooms,
    max_occupants,
    monthly_rent_cents,
    availability_status,
    accessibility_info,
    listing_url,
    source_availability_days
)
SELECT
    id,
    TRIM(name),
    TRIM(street),
    TRIM(city),
    NULLIF(TRIM(neighbourhood), ''),
    TRIM(property_type),
    NULLIF(TRIM(room_type), ''),

    CASE
        WHEN bedrooms >= 0
         AND bedrooms = CAST(bedrooms AS INTEGER)
        THEN CAST(bedrooms AS INTEGER)
    END,

    CASE
        WHEN typeof(accommodates) = 'integer'
         AND accommodates > 0
        THEN accommodates
    END,

    CASE
        WHEN monthly_amount GLOB '*[0-9]*'
         AND monthly_amount NOT GLOB '*[^0-9.]*'
         AND monthly_amount NOT LIKE '%.%.%'
        THEN CAST(
            ROUND(CAST(monthly_amount AS REAL) * 100)
            AS INTEGER
        )
    END,

    'unknown',
    NULL,
    NULLIF(TRIM(listing_url), ''),

    CASE
        WHEN typeof(availability_365) = 'integer'
         AND availability_365 BETWEEN 0 AND 365
        THEN availability_365
    END

FROM source
WHERE typeof(id) = 'integer'
  AND id > 0
  AND TRIM(COALESCE(name, '')) <> ''
  AND TRIM(COALESCE(street, '')) <> ''
  AND TRIM(COALESCE(city, '')) <> ''
  AND TRIM(COALESCE(property_type, '')) <> ''

ON CONFLICT(source_listing_id) DO NOTHING;