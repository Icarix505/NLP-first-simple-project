from pathlib import Path
import pandas as pd

# 0) Paths
DATA_DIR = Path("TripAdvisorTrainingDataProject1")  # <-- change if needed

PATH_REVIEWS = DATA_DIR / "reviews83325.csv"
PATH_PLACES  = DATA_DIR / "Tripadvisor.csv"

PATH_CUISINE = DATA_DIR / "cuisine.csv"
PATH_DIET    = DATA_DIR / "dietary_restrictions.csv" t == "AP":  # Attraction / Attraction Product
        qA = to_set(
PATH_RTYPE   = DATA_DIR / "restaurantType.csv"
PATH_ASUBCAT = DATA_DIR / "AttractionSubCategorie.csv"
PATH_ASUBTYP = DATA_DIR / "AttractionSubType.csv"


# Load all CSVs separately

reviews = pd.read_csv(PATH_REVIEWS, low_memory=False)
places  = pd.read_csv(PATH_PLACES,  low_memory=False)

cuisine = pd.read_csv(PATH_CUISINE, dtype=str)      # lookup id -> name
diet    = pd.read_csv(PATH_DIET,    dtype=str)
rtype   = pd.read_csv(PATH_RTYPE,   dtype=str)
asubcat = pd.read_csv(PATH_ASUBCAT, dtype=str)
asubtyp = pd.read_csv(PATH_ASUBTYP, dtype=str)


# 2) Helpers for multi-ID columns t == "AP":  # Attraction / Attraction Product
        qA = to_set(
def make_lookup_dict(lookup_df: pd.DataFrame) -> dict[str, str]:
    # expects columns: id, name
    return dict(zip(lookup_df["id"].astype(str), lookup_df["name"].astype(str)))

def split_ids(cell) -> list[str]:
    """Turn '26,47,51' into ['26','47','51'] ; NaN -> []"""
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]

def map_ids_to_names(cell, lookup: dict[str, str]) -> list[str]:
    ids = split_ids(cell)
    # keep unknown ids as-is (rare, but avoids losing info)
    return [lookup.get(i, i) for i in ids]

def list_to_pipe(lst: list[str]) -> str:
    return " | ".join(lst)


# 3) Enrich "places" with readable metadata (from lookup CSVs)
cuisine_lu = make_lookup_dict(cuisine)
diet_lu    = make_lookup_dict(diet)
rtype_lu   = make_lookup_dict(rtype)
asubcat_lu = make_lookup_dict(asubcat)
asubtyp_lu = make_lookup_dict(asubtyp)

places_enriched = places.copy()

# Restaurants
places_enriched["cuisine_names"] = places_enriched["restaurantTypeCuisine"].apply(
    lambda x: map_ids_to_names(x, cuisine_lu)
)
places_enriched["dietary_names"] = places_enriched["restaurantDietaryRestrictions"].apply(
    lambda x: map_ids_to_names(x, diet_lu)
)
places_enriched["restaurant_type_names"] = places_enriched["restaurantType"].apply(
    lambda x: map_ids_to_names(x, rtype_lu)
)

# Attractions
places_enriched["attraction_subcategorie_names"] = places_enriched["activiteSubCategorie"].apply(
    lambda x: map_ids_to_names(x, asubcat_lu)
) t == "AP":  # Attraction / Attraction Product
        qA = to_set(
places_enriched["attraction_subtype_names"] = places_enriched["activiteSubType"].apply(
    lambda x: map_ids_to_names(x, asubtyp_lu)
)

# Optional: also create pipe-separated strings (nice for CSV export / display)
places_enriched["cuisine_names_str"] = places_enriched["cuisine_names"].apply(list_to_pipe)
places_enriched["dietary_names_str"] = places_enriched["dietary_names"].apply(list_to_pipe)
places_enriched["restaurant_type_names_str"] = places_enriched["restaurant_type_names"].apply(list_to_pipe)
places_enriched["attraction_subcategorie_names_str"] = places_enriched["attraction_subcategorie_names"].apply(list_to_pipe)
places_enriched["attraction_subtype_names_str"] = places_enriched["attraction_subtype_names"].apply(list_to_pipe)


# 4) Main merge: reviews -> places (idplace -> id)
# Ensure join keys are numeric-compatible (they already are, but this makes it robust)
reviews["idplace"] = pd.to_numeric(reviews["idplace"], errors="coerce").astype("Int64")
places_enriched["id"] = pd.to_numeric(places_enriched["id"], errors="coerce").astype("Int64")

# Keep only useful place columns to avoid bloating RAM (you can add more)
place_cols = [
    "id", "nom", "typeR", "rating", "nbAvis",
    "cuisine_names_str", "dietary_names_str", "restaurant_type_names_str",
    "attraction_subcategorie_names_str", "attraction_subtype_names_str",
]
place_cols = [c for c in place_cols if c in places_enriched.columns]

reviews_places = reviews.merge(
    places_enriched[place_cols],
    left_on="idplace",
    right_on="id",
    how="left",
)

# 5) Sanity checks
match_rate = 1.0 - reviews_places["nom"].isna().mean()
print(f"Merge match rate (reviews -> places): {match_rate:.4%}")
print("Merged shape:", reviews_places.shape)

# Example: show 3 merged rows
print(reviews_places[["idplace","nom","typeR","review"]].head(3))


# 6) Optional: save results
reviews_places.to_csv("reviews_places_merged.csv", index=False)
places_enriched.to_csv("places_enriched.csv", index=False)
