[//]: # Text-Conditioned Astronomical Image Generation with Conditional Normalizing Flows

<div style="display: flex; gap: 12px; flex-wrap: wrap; margin: 20px 0; justify-content: center;">
  <a href="reports/cs766-project-proposal.pdf" style="display: inline-block; padding: 10px 20px; background-color: #159957; color: white; border-radius: 6px; text-decoration: none; font-weight: bold;">Proposal</a>
  <a href="reports/cs766-project-midtermReport.pdf" style="display: inline-block; padding: 10px 20px; background-color: #159957; color: white; border-radius: 6px; text-decoration: none; font-weight: bold;">Midterm Report</a>
</div>

# Team Members
* Yifan Ren — yren86@wisc.edu
* Xuerou Li — xli2732@wisc.edu
* Kathy Jessica Paul — kpaul23@wisc.edu
* Loukik Parab — lparab2@wisc.edu

---

# Project Motivation

The project motivation we had was twofold:
1. Research gap: There aren't a lot of open-source models related to Astronomical data. The models that exist are mainly built at NASA & universities which have good-quality infrastructure to support research, and most models associated with this domain are discriminative i.e. they address tasks such as image-to-text, captioning or identification of celestial objects. We wanted to work on an under-explored topic to make full use of this opportunity.
2. Data gap: There are several reasons why astronomical data is lacking currently.
    1. Infrequent data collection - Astronomical imaging tools, like telescopes, are expensive and bulky. Consequently, large swathes of space are unobserved for longer duration & we often get images taken once a year to understand how the object has changed, whereas having a model would enable us to imagine how one celestial body goes through different phases.
    2. Accurate annotation - Labelling astronomical images requires domain expertise, otherwise there is a risk of miscategorizing celestial phenomena.

---

# Background

Generative models are a class of machine learning models that learn to model the underlying probability distribution of a dataset, enabling the synthesis of new data samples that resemble the training data. Unlike discriminative models which learn to classify or predict labels, generative models learn the joint distribution of inputs and outputs, allowing them to produce novel, realistic outputs from scratch.
There are 3 major types of generative models: Generative Adversarial Networks (GANs), Diffusion Models, Normalizing Flows. Normalizing flows learn an exact, invertible transformation between a simple base distribution and the data distribution. They support exact likelihood computation and single-pass generation, making them mathematically principled and computationally efficient. For astronomical image generation tasks where reproducibility, density estimation, and interpretability matter — normalizing flows offer distinct advantages over GANs and diffusion models.

---

# Dataset

For our project, we decided to use the [NASA Astronomical Picture of the Day (APOD)](https://www.kaggle.com/datasets/ahsanneural/nasa-astronomy-picture-of-the-day-1995-2026/data) dataset derived from Kaggle.
NASA’s APOD program has published one curated astronomical image per day since June 1995, and the compiled dataset aggregates roughly 11,000 entries into a compact CSV file. Each sample consists of a high-resolution astronomical image, an expert-written scientific explanation, and metadata such as title and publication date, forming a naturally aligned paired image–text corpus that is well suited for conditional generative modeling.

## Preprocessing & Cleanup

Here's the preprocessing pipeline that we employed:
![Preprocessing pipeline](assets/data-preprocessing-pipeline.png)

TL;DR - Dropped ~200 entries because of invalid URLs or missing dates or video entries. Retained only captioned images, and caption text was cleaned of formatting syntax with HTML/Markdown keywords. Ensured that only well-captioned (descriptively worded) data items were kept for richer text conditioning.

## Efficient Storage & Data loading

To cope with the storage demands of high-resolution imagery, we initially adopted a streaming-based training pipeline in which only metadata (URLs and captions) are stored locally, images are fetched on the fly during training, and an optional cache retains recently used samples. However, this created a loading latency issue while training on large number of samples, and whenever we trained the model after larger intervals beyond cache retention limit. Therefore, we switched to loading pre-fetched images that were downloaded into the `images/` directory in the repository. The local dataset can be built by running the `download_img.py` script.

The `AstroDataset` class extends PyTorch's `Dataset` and loads pre-saved images from local storage paired with their text explanations. Images are resized to a fixed resolution and converted to tensors. The dataloader samples a configurable subset of the dataset with shuffling enabled during training.

---

# Model & Architecture

Our model consists of two jointly trained networks: a text encoder and a conditional normalizing flow.

### Text Encoder

We use a pretrained `bert-base-uncased` model as a frozen feature extractor. BERT tokenizes the astronomical captions and encodes them into embeddings via the `[CLS]` token of its last hidden state. A single trainable linear projection layer maps these 768-dimensional BERT embeddings down to a `cond_dim`-dimensional context vector, which serves as the conditioning signal for the flow model. Only the projection layer is trained — BERT's weights remain frozen throughout.

### Conditional Glow Flow

The flow model is a multi-scale Glow architecture operating directly in pixel space. For each of `n_levels` levels, the following sequence is applied:

1. **Squeeze Transform** — rearranges spatial dimensions into channels: `[B, C, H, W] → [B, 4C, H/2, W/2]`
2. **ActNorm** — per-channel activation normalization
3. **Invertible 1×1 Convolution** — learnable channel mixing, initialized from a random orthogonal matrix
4. **Affine Coupling Transform** — splits channels by an even/odd mask and transforms one half conditioned on the other via GlowCondNet

**GlowCondNet** is a convolutional network inside each coupling layer that receives the image features concatenated with the spatially expanded context vector, producing the scale and shift parameters for the affine transform. Its last layer is zero-initialized for training stability.

The base distribution is a standard Gaussian matched to the final spatial dimensions after all squeeze operations.

### Training

Both models are trained jointly using the **Adam optimizer** with a learning rate of `1e-5`. The training loss is the negative log-likelihood of real images given their text descriptions:

```
loss = -log p(x | c)
```

Gradient clipping (max norm 1.0) is applied to prevent instability from large log-determinant gradients. Small uniform dequantization noise is added to images before each forward pass to convert discrete pixel values to a continuous distribution.

### Architecture Diagram

![Architecture](assets/glow-architecture.png)

---

# Evaluation metrics

We evaluate our model across three dimensions: Image Realism, Conditional Alignment, Density estimation.

### Image Realism

1. **Fréchet Inception Distance (FID)** — measures the statistical similarity between generated and real images in Inception feature space. Lower is better.
2. **Kernel Inception Distance (KID)** — measures the Maximum Mean Discrepancy between generated and real feature distributions. Complements FID given the moderate dataset size of ~10,800 images.

### Conditional Alignment

3. **CLIP Score** — computes cosine similarity between generated image embeddings and text embeddings in CLIP's joint multimodal space. Measures how well the generated image matches its text description. Higher is better.

### Density Estimation

4. **Log-Likelihood** — computes the exact conditional log-likelihood `log p(x | c)`, providing a principled assessment of the flow model's density estimation quality. A key advantage of normalizing flows over GANs and diffusion models.

### Key Observation

Better FID/KID does not consistently improve CLIP score, revealing a realism vs. alignment tradeoff — the model can generate visually realistic astronomical images while not necessarily reflecting the input text description. This is a direct consequence of training purely on negative log-likelihood, which optimizes for realism but not text alignment.


# Results & Discussion


# Future Work


# References