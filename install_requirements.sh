pip3 install torch==2.2.1 torchvision --index-url https://download.pytorch.org/whl/cu118 --retries 100000 --default-timeout=100
pip3 install -U xformers==0.0.25 --index-url https://download.pytorch.org/whl/cu118 --retries 100000 --default-timeout=100
# lightning
pip3 install lightning
pip3 install torchmetrics
# logging
pip3 install wandb

#formatting
pip3 install black

pip3 install einops
pip3 install -U albumentations
pip3 install pandas
conda install scipy

# for mamba
pip3 install mamba-ssm
pip3 install causal-conv1d

# for pretrained weights
pip3 install timm

# for diff hyperfeatures
pip3 install matplotlib
pip3 install omegaconf
pip3 install diffusers
pip3 install -U fvcore

pip3 install ptflops

# Install faiss
pip3 install faiss
pip3 install rotary_embedding_torch