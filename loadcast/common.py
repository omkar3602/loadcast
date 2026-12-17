import os

import psycopg

DB = os.environ.get("LC_DB", "postgresql://gridwatch@127.0.0.1:5434/gridwatch")

# Each grid operator's clock, and the cities whose weather drives its demand (the same ones GridWatch uses).
ZONES = {"PJM": "America/New_York", "MISO": "America/Chicago", "ERCO": "America/Chicago", "CISO": "America/Los_Angeles",
         "NYIS": "America/New_York", "ISNE": "America/New_York"}
NAMES = {"PJM": "PJM (Mid-Atlantic, Chicago)", "MISO": "MISO (Midwest, Louisiana)", "ERCO": "ERCOT (Texas)", "CISO": "CAISO (California)",
         "NYIS": "NYISO (New York)", "ISNE": "ISO New England"}
CITIES = {
    "PJM": [(39.87, -75.23), (41.96, -87.93), (38.85, -77.03), (39.99, -82.88), (40.48, -80.21)],
    "MISO": [(44.88, -93.23), (42.23, -83.33), (39.73, -86.28), (38.75, -90.37), (29.99, -90.25)],
    "ERCO": [(32.90, -97.02), (29.98, -95.36), (29.54, -98.48)],
    "CISO": [(33.94, -118.39), (36.78, -119.72), (32.73, -117.18), (37.62, -122.37)],
    "NYIS": [(40.78, -73.88), (42.75, -73.80), (42.94, -78.74)],
    "ISNE": [(42.36, -71.01), (41.94, -72.68)],
}
ISSUE_HOUR = 10      # local time, the day before


def connect(**kw):
    return psycopg.connect(DB, options="-c timezone=UTC", **kw)
