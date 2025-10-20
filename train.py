import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from models.model import Matcher
from data.datamodule import CorrespondenceDataModule
from trainers.trainer import setup_trainer

from lightning.pytorch import seed_everything

import torch
import yaml
import argparse


# Set matrix multiplication precision to medium
torch.set_float32_matmul_precision("medium")

# Fix seed during training
seed_everything(42)

# Load configuration parameters

# Add argument parser
parser = argparse.ArgumentParser(description='Train the Matcher model')
parser.add_argument('--config', type=str,
                default="configs/config.yaml",
                help='Path to the config YAML file')

args = parser.parse_args()

# Load configuration parameters
with open(args.config, "r") as f:
    config = yaml.safe_load(f)

# Initialize data module
data_module = CorrespondenceDataModule(**config["data_module_params"])

# Initialize model

if config["checkpoint_path"]:
    model = Matcher.load_from_checkpoint(config["checkpoint_path"], strict=False)
else:
    model = Matcher(**config["model_params"])


# Setup trainer
trainer = setup_trainer(**config["trainer_params"])

# Train the model
if config["checkpoint_path"]:
    trainer.validate(model, datamodule=data_module)
else:
    trainer.fit(model, datamodule=data_module)
# trainer.validate(model, datamodule=data_module)

# TODO: Load best pck / best loss model
# TODO: Using `DistributedSampler` with the dataloaders. During `trainer.test()`, it is recommended to use `Trainer(devices=1, num_nodes=1)` to ensure each sample/batch gets evaluated exactly once. Otherwise, multi-device settings use `DistributedSampler` that replicates some samples to make sure all devices have same batch size in case of uneven inputs.
# if not config["trainer_params"]["debug"]:
#     trainer.test(datamodule=data_module)
