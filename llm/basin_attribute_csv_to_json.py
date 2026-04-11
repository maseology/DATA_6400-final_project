import json

import pandas as pd


def convert_csv_to_json(path_csv: str, path_json: str, dict_columns: list[str]) -> None:
    # Read CSV
    df = pd.read_csv(path_csv)

    # Convert string dictionaries into real dictionaries
    for col in dict_columns:
        df[col] = df[col].apply(lambda x: json.loads(x) if pd.notna(x) else {})

    # Convert dataframe to list of dictionaries
    records = df.to_dict(orient="records")

    # Save to JSON file
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=4)

    print(f"Conversion complete. Saved to {path_json}")


def main():
    try:
        # V1
        convert_csv_to_json(
            path_csv="../shp/04-basinOverlay_v1.csv",
            path_json="../shp/04-basinOverlay_v1.json",
            dict_columns=[
                "surface_type",
                "canopy_cover",
                "surficial_geology",
                "physiographic_region"
            ]
        )
        # V2
        convert_csv_to_json(
            path_csv="../shp/04-basinOverlay_v2.csv",
            path_json="../shp/04-basinOverlay_v2.json",
            dict_columns=[
                "land_use",
                "surficial_geology",
                "physiographic_region"
            ]
        )
    except Exception as e:
        print(e)
    finally:
        print(f"Conversion complete!")


if __name__ == "__main__":
    main()
