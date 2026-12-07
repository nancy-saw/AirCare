
from datasets import load_dataset
from pathlib import Path

DATASET_NAME = "AkshayKarthick/india-weather-air-quality"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw"

RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)

datasets_to_download = {
    "weather": "weather_daily.csv",
    "air_quality": "air_quality_daily.csv",
    "cities": "cities.csv"
}

for config_name, file_name in datasets_to_download.items():
    print(f"\nDownloading {config_name} dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        config_name,
        split="train"
    )

    df = dataset.to_pandas()

    output_path = RAW_DATA_PATH / file_name
    df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

print("\nAll datasets downloaded successfully!")
