import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.set_page_config(page_title="FairPrice Property", page_icon="🏠")

MODELS = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_files():
    model = joblib.load(MODELS / "linear_model.joblib")
    model_columns = joblib.load(MODELS / "model_columns.joblib")
    input_columns = joblib.load(MODELS / "input_columns.joblib")
    profile = joblib.load(MODELS / "community_profile.joblib")
    options = joblib.load(MODELS / "options.joblib")
    return model, model_columns, input_columns, profile, options


model, model_columns, input_columns, profile, options = load_files()

st.title("FairPrice Property")
st.write("Estimate the price of a resale property in Dubai.")

community = st.selectbox("Community", options["communities"])
property_type = st.selectbox("Property type", list(options["type_map"].keys()))
area = st.number_input("Area (sqft)", min_value=options["area_min"], max_value=options["area_max"], value=1000, step=50)
year_built = st.number_input("Year built", min_value=options["year_built_min"], max_value=options["year_built_max"], value=2018, step=1)

view = st.selectbox("View", options["view"])
furnishing = st.selectbox("Furnishing", options["furnishing"])
condition = st.selectbox("Condition", options["condition"])
parking = st.number_input("Parking spaces", min_value=0, max_value=6, value=1, step=1)
chiller = st.checkbox("Chiller included")

category = options["type_map"][property_type]["property_category"]
bedrooms = options["type_map"][property_type]["bedrooms"]

floor = 0
total_floors = 0
if category == "apartment":
    total_floors = st.number_input("Floors in the building", min_value=1, max_value=80, value=20, step=1)
    floor = st.number_input("Floor of the apartment", min_value=0, max_value=80, value=5, step=1)

if st.button("Estimate price"):
    if category == "apartment" and floor > total_floors:
        st.error("The apartment floor cannot be higher than the number of floors in the building.")
    else:
        row = profile.loc[community]
        year = options["listing_year"]
        floor_ratio = floor / total_floors if total_floors > 0 else 0.0

        details = {
            "community": community,
            "zone": row["zone"],
            "is_freehold": bool(row["is_freehold"]),
            "lat": float(row["lat"]),
            "lon": float(row["lon"]),
            "property_category": category,
            "property_type": property_type,
            "bedrooms": bedrooms,
            "area_sqft": area,
            "floor": floor,
            "total_floors": total_floors,
            "year_built": year_built,
            "view": view,
            "furnishing": furnishing,
            "condition": condition,
            "parking_spaces": parking,
            "chiller_included": chiller,
            "metro_station": row["metro_station"],
            "metro_line": row["metro_line"],
            "metro_distance_min": float(row["metro_distance_min"]),
            "metro_distance_type": row["metro_distance_type"],
            "to_burj_khalifa_km": float(row["to_burj_khalifa_km"]),
            "mortgage_rate_at_listing": options["mortgage_rate"],
            "listed_before_built": year_built > year,
            "listing_year": year,
            "listing_month": options["listing_month"],
            "property_age": year - year_built,
            "months_since_2020": options["months_since_2020"],
            "floor_ratio": floor_ratio,
            "is_walk_to_metro": int(row["metro_distance_type"] == "walk"),
        }

        new = pd.DataFrame([details])[input_columns]
        new = pd.get_dummies(new)
        new = new.reindex(columns=model_columns, fill_value=0).astype(float)
        price = float(np.exp(model.predict(new)[0]))
        low = price * 0.8
        high = price * 1.2

        st.metric("Estimated price", f"${price:,.0f}")
        st.text(f"Likely range: ${low:,.0f} to ${high:,.0f}")
        st.caption(f"About AED {price * 3.6725:,.0f}")

st.divider()
st.caption(
    "This is an estimate from a machine learning model trained on a Kaggle dataset "
    "(listings from 2020 to April 2026). It is not a valuation. In testing, about 80% of "
    "properties were within 20% of the estimate."
)
