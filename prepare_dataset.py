from pathlib import Path
import shutil
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

RAW_DATASET_DIR = BASE_DIR / "raw_dataset"
PREPARED_DATASET_DIR = BASE_DIR / "dataset"

BENIGN_DIR = PREPARED_DATASET_DIR / "benign"
MALIGNANT_DIR = PREPARED_DATASET_DIR / "malignant"

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]


def create_folders():
    BENIGN_DIR.mkdir(parents=True, exist_ok=True)
    MALIGNANT_DIR.mkdir(parents=True, exist_ok=True)


def find_csv_files():
    return list(RAW_DATASET_DIR.rglob("*.csv"))


def find_image_files():
    images = []

    for ext in IMAGE_EXTENSIONS:
        images.extend(RAW_DATASET_DIR.rglob(f"*{ext}"))

    return images


def detect_label_column(df):
    possible_columns = [
        "pathology",
        "label",
        "class",
        "diagnosis",
        "assessment"
    ]

    for col in df.columns:
        if col.lower().strip() in possible_columns:
            return col

    return None


def detect_filename_column(df):
    possible_columns = [
        "image file path",
        "image_path",
        "file_path",
        "filename",
        "file name",
        "image"
    ]

    for col in df.columns:
        if col.lower().strip() in possible_columns:
            return col

    return None


def prepare_from_csv():
    create_folders()

    csv_files = find_csv_files()

    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found inside raw_dataset folder.\n"
            "Please place CBIS-DDSM dataset inside raw_dataset."
        )

    all_images = find_image_files()

    if not all_images:
        raise FileNotFoundError(
            "No image files found inside raw_dataset folder.\n"
            "Please make sure dataset images are jpg/png/jpeg/bmp."
        )

    print(f"Found CSV files: {len(csv_files)}")
    print(f"Found images: {len(all_images)}")

    copied_benign = 0
    copied_malignant = 0

    for csv_file in csv_files:
        print(f"\nReading CSV: {csv_file}")

        try:
            df = pd.read_csv(csv_file)
        except Exception as e:
            print(f"Could not read CSV: {csv_file}")
            print(e)
            continue

        label_col = detect_label_column(df)
        file_col = detect_filename_column(df)

        if label_col is None:
            print("No label/pathology column found in this CSV.")
            print("Columns:", list(df.columns))
            continue

        print(f"Using label column: {label_col}")

        for index, row in df.iterrows():
            label_value = str(row[label_col]).lower()

            if "malignant" in label_value:
                target_dir = MALIGNANT_DIR
                target_label = "malignant"
            elif "benign" in label_value:
                target_dir = BENIGN_DIR
                target_label = "benign"
            else:
                continue

            matched_image = None

            if file_col:
                file_value = str(row[file_col]).replace("\\", "/")
                file_name = Path(file_value).name

                for image_path in all_images:
                    if image_path.name == file_name:
                        matched_image = image_path
                        break

            if matched_image is None:
                continue

            new_name = f"{target_label}_{index}_{matched_image.name}"
            destination = target_dir / new_name

            shutil.copy2(matched_image, destination)

            if target_label == "benign":
                copied_benign += 1
            else:
                copied_malignant += 1

    print("\nDataset preparation completed.")
    print("Benign images copied:", copied_benign)
    print("Malignant images copied:", copied_malignant)

    if copied_benign == 0 or copied_malignant == 0:
        print("\nWarning:")
        print("Images were not copied properly.")
        print("Your dataset CSV columns may be different.")
        print("Send me screenshot of CSV columns, I will adjust the script.")


if __name__ == "__main__":
    prepare_from_csv()