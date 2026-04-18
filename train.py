from Data.dataset import AstroDataset
from models.llm_encoder import TextEncoder
# Assuming you saved the Glow architecture in glow_model.py
from models.flow_model import GlowModel 
from tqdm import tqdm
import pandas as pd
import os
import torch
from torch.utils.data import DataLoader
from time import time as tick
import datetime

def train(df, samples=3000, epochs=100, image_shape=(3, 128, 128), batch_size=32, lr=1e-5, device="cuda", cond_dim=128, n_levels=3, n_steps=8):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    
    df_sub = df.sample(min(samples, len(df)), ignore_index=True, random_state=42)
    dataset = AstroDataset(df_sub)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    text_enc = TextEncoder(out_dim=cond_dim).to(device)
    flow = GlowModel(img_shape=image_shape, cond_dim=cond_dim, n_levels=n_levels, n_steps=n_steps).to(device)

    optimizer = torch.optim.Adam(
        list(flow.parameters()) + list(text_enc.proj.parameters()), lr=lr
    )

    for epoch in tqdm(range(epochs)):
        total_loss = 0.0
        flow.train()
        
        for images, texts in loader:
            images = images.to(device)
            images = images + torch.rand_like(images) / 256.0
            
            texts = list(texts)           
            context = text_enc(texts)     # [B, 128]

            loss = -flow.log_prob(images, context).mean()

            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{epochs}, loss={avg_loss:.4f}")

    return flow, text_enc

def save_model(path, flow, llm, flow_name, llm_name):
    os.makedirs(path, exist_ok=True)
    flow_path = os.path.join(path, flow_name)
    llm_path = os.path.join(path, llm_name)

    torch.save(flow.state_dict(), flow_path)
    torch.save(llm.state_dict(), llm_path)
    print(f"Models saved to {path}")

def load_glow_models(path, 
                     flow_model_name='glow-ckpt.pth', 
                     llm_model_name='llm-ckpt.pth',
                     img_shape=(3, 224, 224), 
                     cond_dim=128, 
                     n_levels=3, 
                     n_steps=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    flow = GlowModel(img_shape=img_shape, cond_dim=cond_dim, n_levels=n_levels, n_steps=n_steps)
    llm = TextEncoder(out_dim=cond_dim)
    
    flow_path = os.path.join(path, flow_model_name)
    llm_path = os.path.join(path, llm_model_name)

    if os.path.exists(flow_path):
        flow.load_state_dict(torch.load(flow_path, map_location=device))
        print("Loaded Glow weights.")
    
    if os.path.exists(llm_path):
        llm.load_state_dict(torch.load(llm_path, map_location=device))
        print("Loaded LLM weights.")
    
    flow.to(device).eval()
    llm.to(device).eval()
    return flow, llm

if __name__ == '__main__':
    nasa = pd.read_csv('./Data/apod_preloaded_dataset.csv')
    nasa_train = nasa[nasa.split == 'train']
    
    t0 = tick()
    
    flow, text_enc = train(
        nasa_train, 
        samples=8000, 
        epochs=80, 
        image_shape=(3,224,224),
        batch_size=4,
        lr=1e-5, 
        device="cuda", 
        cond_dim=1024,
        n_levels=5, 
        n_steps=18
    )
    
    print(f'Train time: {datetime.timedelta(seconds=int(tick() - t0))}')
    
    checkpoint_dir = '/scr/yren/cs766-astro-image-generation/checkpoints/'
    save_model(checkpoint_dir, 
               flow=flow, 
               llm=text_enc,
               flow_name='glow-ckpt-5.pth',
               llm_name='llm-ckpt-5.pth')