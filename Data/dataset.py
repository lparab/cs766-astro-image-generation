import pandas as pd
import requests
from PIL import Image
from io import BytesIO
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class AstroDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.url_col = 'hdurl'
        self.text_col = 'explanation'
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.df)

    def _fetch_gif(self, url):
        # Download a GIF and return its first frame as an RGB Image
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        img = Image.open(BytesIO(response.content))
        img.seek(0) # first frame
        return img.convert("RGB")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        url = row[self.url_col]
        text = row[self.text_col]

        image = self._fetch_gif(url)
        image = self.transform(image)

        return image, text