"""Static non-PII product catalog and metro pincode reference data for Kestrel Home."""

from __future__ import annotations

PRODUCTS_CATALOG: dict[str, dict] = {
    "KH-AF-01": {"family": "Air Fryer", "model_name": "Kestrel Air Fryer Lite", "list_price_inr": 5199.0, "warranty_months": 12, "launch_date": "2023-11-04"},
    "KH-AF-02": {"family": "Air Fryer", "model_name": "Kestrel Air Fryer Pro", "list_price_inr": 6499.0, "warranty_months": 12, "launch_date": "2023-09-07"},
    "KH-AF-03": {"family": "Air Fryer", "model_name": "Kestrel Air Fryer Max", "list_price_inr": 8773.0, "warranty_months": 12, "launch_date": "2024-02-02"},
    "KH-MG-01": {"family": "Mixer Grinder", "model_name": "Kestrel Mixer Grinder Lite", "list_price_inr": 3199.0, "warranty_months": 24, "launch_date": "2023-05-27"},
    "KH-MG-02": {"family": "Mixer Grinder", "model_name": "Kestrel Mixer Grinder Pro", "list_price_inr": 3999.0, "warranty_months": 24, "launch_date": "2023-09-20"},
    "KH-MG-03": {"family": "Mixer Grinder", "model_name": "Kestrel Mixer Grinder Max", "list_price_inr": 5398.0, "warranty_months": 24, "launch_date": "2024-12-09"},
    "KH-WP-01": {"family": "Water Purifier", "model_name": "Kestrel Water Purifier Lite", "list_price_inr": 11999.0, "warranty_months": 12, "launch_date": "2024-09-03"},
    "KH-WP-02": {"family": "Water Purifier", "model_name": "Kestrel Water Purifier Pro", "list_price_inr": 14999.0, "warranty_months": 12, "launch_date": "2023-11-19"},
    "KH-WP-03": {"family": "Water Purifier", "model_name": "Kestrel Water Purifier Max", "list_price_inr": 20248.0, "warranty_months": 12, "launch_date": "2023-10-16"},
    "KH-RV-01": {"family": "Robot Vacuum", "model_name": "Kestrel Robot Vacuum Lite", "list_price_inr": 17599.0, "warranty_months": 12, "launch_date": "2024-03-06"},
    "KH-RV-02": {"family": "Robot Vacuum", "model_name": "Kestrel Robot Vacuum Pro", "list_price_inr": 21999.0, "warranty_months": 12, "launch_date": "2024-01-27"},
    "KH-RV-03": {"family": "Robot Vacuum", "model_name": "Kestrel Robot Vacuum Max", "list_price_inr": 29698.0, "warranty_months": 12, "launch_date": "2023-10-26"},
    "KH-IC-01": {"family": "Induction Cooktop", "model_name": "Kestrel Induction Cooktop Lite", "list_price_inr": 2399.0, "warranty_months": 12, "launch_date": "2024-05-16"},
    "KH-IC-02": {"family": "Induction Cooktop", "model_name": "Kestrel Induction Cooktop Pro", "list_price_inr": 2999.0, "warranty_months": 12, "launch_date": "2023-11-09"},
    "KH-IC-03": {"family": "Induction Cooktop", "model_name": "Kestrel Induction Cooktop Max", "list_price_inr": 4048.0, "warranty_months": 12, "launch_date": "2025-01-28"},
    "KH-CF-01": {"family": "Ceiling Fan", "model_name": "Kestrel Ceiling Fan Lite", "list_price_inr": 2799.0, "warranty_months": 24, "launch_date": "2024-09-27"},
    "KH-CF-02": {"family": "Ceiling Fan", "model_name": "Kestrel Ceiling Fan Pro", "list_price_inr": 3499.0, "warranty_months": 24, "launch_date": "2023-10-15"},
    "KH-CF-03": {"family": "Ceiling Fan", "model_name": "Kestrel Ceiling Fan Max", "list_price_inr": 4723.0, "warranty_months": 24, "launch_date": "2024-10-12"},
    "KH-RH-01": {"family": "Room Heater", "model_name": "Kestrel Room Heater Lite", "list_price_inr": 1999.0, "warranty_months": 12, "launch_date": "2023-07-29"},
    "KH-RH-02": {"family": "Room Heater", "model_name": "Kestrel Room Heater Pro", "list_price_inr": 2499.0, "warranty_months": 12, "launch_date": "2024-02-21"},
    "KH-RH-03": {"family": "Room Heater", "model_name": "Kestrel Room Heater Max", "list_price_inr": 3373.0, "warranty_months": 12, "launch_date": "2024-12-23"},
}

METRO_PIN_PREFIXES = {"110", "400", "411", "500", "560", "600"}
KNOWN_PIN_PREFIXES = {"000", "110", "400", "411", "440", "500", "560", "600"}

CITY_TO_STATE: dict[str, str] = {
    "Aurangabad": "MH",
    "Bengaluru": "KA",
    "Bhopal": "MP",
    "Chennai": "TN",
    "Coimbatore": "TN",
    "Delhi": "DL",
    "Hubballi": "KA",
    "Hyderabad": "TS",
    "Indore": "MP",
    "Jaipur": "RJ",
    "Kota": "RJ",
    "Lucknow": "UP",
    "Mumbai": "MH",
    "Mysuru": "KA",
    "Nagpur": "MH",
    "Nashik": "MH",
    "Pune": "MH",
    "Warangal": "TS",
}
