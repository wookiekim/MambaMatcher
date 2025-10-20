import pytorch_lightning as pl
from models.model import MyModel
from data.datasets import MyDataModule
import yaml

# Load configuration parameters
with open("configs/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Initialize data module
data_module = MyDataModule(**config["data_module_params"])

# Initialize model from a checkpoint
model = MyModel.load_from_checkpoint(
    checkpoint_path="checkpoints/best-checkpoint.ckpt", **config["model_params"]
)

# Initialize the trainer with necessary configs
trainer = pl.Trainer(gpus=config["trainer_params"]["gpus"])

# Evaluate the model
trainer.test(model, datamodule=data_module)
