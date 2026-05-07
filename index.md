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

**Note**: One of the major challenges we faced was with Compute availability. Since our system fetches high-resolution images and transforms them into low-scale vector objects, we were unable to train on more than 8000 images even with the CHTC machines & our own laptops. This led to severe performance hindrance that may be resolved by better architectural decisions or larger compute allocation!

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

Better FID/KID does not consistently improve CLIP score, revealing a realism vs. alignment tradeoff - the model can generate visually realistic astronomical images while not necessarily reflecting the input text description. This is a direct consequence of training purely on negative log-likelihood, which optimizes for realism but not text alignment.

---

# A new SOTA baseline - STARflow

While researching existing normalizing flow models, we could not find models that were dedicated for astronomical image generation task. Therefore, we looked for generalized models and identified [STARFlow (Scaling Transformer AutoRegressive Flow)](https://github.com/apple/ml-starflow) by Apple ML as the current state-of-the-art in text-conditioned image generation using normalizing flows. Released in late 2025, STARFlow combines autoregressive Transformer blocks with normalizing flows, operating in the latent space of a pretrained VAE encoder rather than pixel space.

Its architecture differs from ours in three key ways:

1. **Flow type** — autoregressive Transformer flow vs. our Glow coupling flow
2. **Operating space** — VAE latent space vs. our pixel space, reducing dimensionality ~50× and improving training stability
3. **Text encoder** — T5-XL vs. our frozen BERT, providing richer semantic representations for conditioning

We use STARFlow as a reference baseline in our quantitative and qualitative evaluation. Given the significant differences in scale — 3.8B parameters and ~700M training pairs vs. our ~8,000 APOD images — the comparison is not directly fair, but serves to situate our results within the broader landscape of normalizing flow-based image generation.

![STARFlow Architecture](assets/starflow-architecture.png)

---

# Results & Discussion

### Initial Results

Early model configurations produced largely incoherent outputs, as shown below. Several failure modes were observed across configurations:

![Failed Generations](assets/failed-image-generation.png)

1. **Black images** — numerical instability in the flow caused out-of-range values clamped to zero, common in deeper configurations before convergence
2. **Pixelated artifacts** — checkerboard patterns arising from the squeeze transform at low resolutions
3. **Blurry textures** — coarse but unstructured outputs with no semantic correspondence to the input caption

These failure modes highlight the core challenge of training normalizing flows in pixel space at scale — the model must simultaneously learn realistic image structure and meaningful text conditioning, without any explicit alignment objective.

### Quantitative Results

We trained seven model configurations varying resolution, depth, conditioning dimension, and training samples, and compared against STARFlow as a reference baseline.

![Quantitative Comparison](assets/quantitative-comparison.png)

Key observations:

1. **Resolution effect** — increasing resolution from 96×96 to 224×224 consistently improves FID and KID, as higher resolution preserves more structural detail for the flow to learn from.
2. **Model capacity** — deeper models with more levels and steps improve distribution matching.
3. **Realism vs. alignment tradeoff** — glow-5 achieves the best FID and KID but not the best CLIP score; glow-3 achieves the best CLIP score despite lower realism metrics.
4. **STARFlow gap** — STARFlow outperforms all our configurations across all metrics, operating in latent space with a much larger text encoder and guidance mechanism.

### Qualitative Comparison

The qualitative comparison below uses the prompt *"Meteor streak across night sky"*:

![Qualitative Comparison](assets/qualitative-comparison.png)

STARFlow generates a sharp, semantically precise meteor streak with a clear trajectory and realistic color, while our model (glow-3) produces a blurry, gray texture that captures coarse brightness patterns but lacks fine structural detail and semantic precision. This gap reflects three key differences: STARFlow operates in VAE latent space rather than pixel space, uses a much larger text encoder (T5-XL vs. frozen BERT), and applies classifier-free guidance at inference time to amplify text alignment — none of which our model currently implements.

It is worth noting that this comparison is not entirely fair — STARFlow is a general-purpose model trained on ~700M image-text pairs, while our model is trained on ~8,000 APOD images under significant compute constraints. The gap in performance is expected and reflects the difference in scale rather than a fundamental limitation of the Glow architecture for this task.

# Future Work


# References