from tqdm import tqdm
import pandas as pd
import os
import subprocess


PATH_CSV = '/scr/yren/cs766-astro-image-generation/Data/apod_preloaded_dataset.csv'
PATH = '/scr/yren/ml-starflow/logs/real_images'
meta = pd.read_csv(PATH_CSV)

files = os.listdir(PATH)
txts = [file for file in files if file.endswith('.txt')]



def gen_command(txt):
    return [
        "bash", 
        "scripts/test_sample_image.sh",
        txt.strip() # Strip removes trailing newlines
    ]
    
def run_command(command:str):
    result = subprocess.run(
                    command,
                    shell=False,
                    # capture_output=True,
                    check=True,
                    text=True,
                    env=os.environ
    )
    

for idx, txt in tqdm(enumerate(txts), total=len(txts)):
    with open(os.path.join(PATH, f'{idx}.txt')) as f:
        txt = f.read()
        
    run_command(gen_command(txt=txt))
    
    
    