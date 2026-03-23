from Data.dataset import AstroDataset
from models.llm_encoder import TextEncoder
from models.flow_model import ConditionalFlow
from tqdm import tqdm
import pandas as pd


def train(df, epochs=10, batch_size=32, lr=1e-4, device="cuda"):
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # Dataset & loader  (your AstroDataset returns (image_tensor, text_string))
    dataset = AstroDataset(df)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    text_enc = TextEncoder(out_dim=128).to(device)
    flow = ConditionalFlow(img_dim=224*224*3, cond_dim=128, n_layers=4).to(device)

    optimizer = torch.optim.Adam(
        list(flow.parameters()) + list(text_enc.proj.parameters()), lr=lr
    )

    for epoch in tqdm(range(epochs)):
        total_loss = 0.0
        for images, texts in loader:
            images = images.to(device)
            texts = list(texts)           # tuple → list of strings

            context = text_enc(texts)      # [B, 128]
            loss = -flow.log_prob(images, context).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

    return flow, text_enc


if __name__ == '__main__':
    nasa = pd.read_csv('../Data/apod_clean.csv')
    train(nasa, epochs=10, batch_size=32, lr=1e-4, device="cuda")