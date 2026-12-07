
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

files = {
    "Cities": "cities.csv",
    "Weather": "weather_daily.csv",
    "Air Quality": "air_quality_daily.csv"
}

for dataset_name, file_name in files.items():

    file_path = RAW_DATA_PATH / file_name

    print("\n" + "=" * 60)
    print(f"DATASET: {dataset_name.upper()}")
    print("=" * 60)

    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    df = pd.read_csv(file_path)

    print("\n1. DATASET DIMENSIONS")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    print("\n3. DATA TYPES")
    print(df.dtypes)

    print("\n4. MISSING VALUES")
    print(df.isnull().sum())

    print("\n5. DUPLICATE ROWS")
    print(df.duplicated().sum())

    print("\n6. FIRST FIVE RECORDS")
    print(df.head())

    print("\n7. STATISTICAL SUMMARY")
    print(df.describe(include="all").to_string())

print("\nDATA INSPECTION COMPLETED!")
