import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from models.model import Matcher
from data.datamodule import CorrespondenceDataModule
from trainers.trainer import setup_trainer

from lightning.pytorch import seed_everything

import torch
import yaml

# Set matrix multiplication precision to medium
torch.set_float32_matmul_precision("medium")

# Fix seed during training
seed_everything(42)

# Load configuration parameters
with open("configs/config_test.yaml", "r") as f:
    config = yaml.safe_load(f)

# Initialize data module
data_module = CorrespondenceDataModule(**config["data_module_params"])

# Initialize model

if config["checkpoint_path"]:
    model = Matcher.load_from_checkpoint(config["checkpoint_path"], strict=False)
else:
    print("NOTE: No checkpoint specified, using default model")
    model = Matcher(**config["model_params"])

# Setup trainer
trainer = setup_trainer(**config["trainer_params"])

trainer.test(model, datamodule=data_module)
