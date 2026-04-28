# cs766-astro-image-generation
CS766, SP26 Project: Astronomical Image Generation

# Reproducing starflow experiment

```bash
# Clone repository
git clone https://github.com/apple/ml-starflow
cd ml-starflow
```

```bash
# Activate env & download pretrained model
conda env create -f starflow/cs766-project-env.yaml
conda activate starflow
# move to ml-starflow repository
mkdir ckpts
hf download apple/starflow starflow_3B_t2i_256x256.pth --local-dir /scr/yren/ml-starflow/ckpts/
# copy starflow/gen_astro.py to ml-starflow/
```

```python
python3 gen_astro.py
```