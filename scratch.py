from PIL import Image
import io
import csv
import sys, os
import requests
from tqdm import tqdm
from pathlib import Path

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

def sort_images_into_folders():
    from pathlib import Path
    import shutil

    images_per_folder = 500
    total_images = 10717  # 0 to 10716 inclusive

    for i in range(total_images):
        folder_num = i // images_per_folder
        folder_path = Path(f"images/batch_{folder_num:04d}")
        folder_path.mkdir(parents=True, exist_ok=True)

        src = Path(f"images/{i}.png")
        dst = folder_path / f"{i}.png"

        if src.exists():
            shutil.move(str(src), str(dst))
        else:
            print(f"Missing: {src}")

def generate_drive_images_dataset():
    max_limit = 8000

    new_data = []
    with open('Data/apod_clean.csv', 'r') as datafile:
        dataReader = csv.DictReader(datafile)

        fieldnames = dataReader.fieldnames
        fieldnames.append('img_index')
        print(fieldnames)

        row_counter = 0
        images_per_folder = 500
        for row_num, row in enumerate(dataReader):
            # if row_num == 2:
            #     print(row.keys())
            folder_num = row_num // images_per_folder
            folder_path = Path(f"images/batch_{folder_num:04d}")

            if row_num >= max_limit or not os.path.exists(f"{folder_path}/{row_num}.png"):
                continue

            row['img_index'] = row_num
            row.pop('')
            new_data.append(row)
            row_counter += 1
    
    print(f"Processed {row_counter} rows finally.")
    fieldnames.pop(0)

    with open('Data/apod_preloaded_dataset.csv', 'w') as outfile:
        dataWriter = csv.DictWriter(outfile, fieldnames=fieldnames, extrasaction="ignore")

        dataWriter.writeheader()
        dataWriter.writerows(new_data)
    
    return


def main():
    # download_images()
    # check_files_downloaded()
    # clean_apod_dataset()
    # sort_images_into_folders()
    generate_drive_images_dataset()

if __name__ == "__main__":
    main()