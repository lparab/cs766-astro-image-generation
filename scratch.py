from PIL import Image
import io
import csv
import sys, os
import requests
from tqdm import tqdm

def download_images():
    with open('data/apod_clean.csv', 'r') as csv_file:
        dataReader = csv.DictReader(csv_file)

        for row_number, row in tqdm(enumerate(dataReader)):
            url = row['hdurl']
            best_url = row['best_url']
            output_path = f"images/{row_number}.png"

            if not row['media_type'] == 'image':
                tqdm.write(f"Skipping row {row_number} - media type is not image but {row['media_type']}")
                continue

            if os.path.exists(output_path):
                # tqdm.write(f"{row_number}")
                continue

            if not url:
                if not best_url:
                    tqdm.write(f"Skipping row {row_number} because no URLs available")
                    continue
                else:
                    url = best_url

            try:
                response = requests.get(url, timeout=15)
                response.raise_for_status()

                img = Image.open(io.BytesIO(response.content))

                if img.mode in ['P', 'RGBA']:
                    final_img = img.convert('RGBA').convert('RGB')
                elif img.mode != 'RGB':
                    final_img = img.convert('RGB')
                else:
                    final_img = img
                
                final_img.save(output_path, 'PNG')
            except requests.exceptions.RequestException as e:
                tqdm.write(f"Failed to download image at row {row_number} - {e}")
            except Exception as e:
                tqdm.write(f"Failed to process image at row {row_number} - {e}")

def check_files_downloaded():
    max_file_name = 10716

    for num in range(max_file_name):
        if os.path.exists(f"images/{num}.png"):
            continue
        else:
            print(f"Image {num} not loaded")

def clean_apod_dataset():
    import pandas as pd

    df = pd.read_csv('data/apod_clean.csv')
    new_df = df.drop(index=[601, 8187, 8588, 9677])
    new_df.to_csv('data/apod_valid_images.csv', index=False)

def main():
    # download_images()
    # check_files_downloaded()
    clean_apod_dataset()

if __name__ == "__main__":
    main()