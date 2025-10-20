import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.profilers import Profiler, AdvancedProfiler
from lightning.pytorch.accelerators import find_usable_cuda_devices


import torch
import time



class SimpleMemoryProfiler(Profiler):
    def __init__(self):
        super().__init__()
        self.memory_data = {}
        self.time_data = {}
        self.start_times = {}
        self.total_memory = 0
        self.total_time = 0

    def start(self, action_name):
        super().start(action_name)
        # Reset peak memory stats and record the start time in milliseconds
        torch.cuda.reset_peak_memory_stats()
        self.start_times[action_name] = time.time()

    def stop(self, action_name):
        super().stop(action_name)
        # Record the peak memory usage and the duration for the action in milliseconds
        end_time = time.time()
        memory = torch.cuda.max_memory_allocated() / (1024**2)  # Convert bytes to MB
        duration_ms = (end_time - self.start_times[action_name]) * 1000  # Convert seconds to milliseconds
        
        if action_name not in self.memory_data:
            self.memory_data[action_name] = memory
            self.time_data[action_name] = duration_ms
        else:
            # Update if the new measurement is higher than the previous
            if memory > self.memory_data[action_name]:
                self.memory_data[action_name] = memory
            if duration_ms > self.time_data[action_name]:
                self.time_data[action_name] = duration_ms

        # Update total memory and time used so far
        self.total_memory = max(self.total_memory, memory)
        self.total_time += duration_ms

    def summary(self):
        # Print a detailed summary of memory and time usage, including totals
        print("Action Summary:")
        for action in self.memory_data:
            memory = self.memory_data[action]
            duration_ms = self.time_data[action]
            print(f"{action}: {memory:.2f} MB, {duration_ms:.2f} ms")
        
        print(f"Total Memory Used (peak across actions): {self.total_memory:.2f} MB")
        print(f"Total Time Used (cumulative): {self.total_time:.2f} ms")


def setup_trainer(
    dirpath="checkpoints/",
    val_check_interval=1,
    patience=10,
    log_every=10,
    max_epochs=30,
    devices=1,
    debug=False,
):
    # Configure callbacks for checkpointing and early stopping
    # Save every 10th epoch
    checkpoint_callback_10th_epoch = ModelCheckpoint(
        dirpath=dirpath,
        filename="{epoch}",  # Saves the checkpoint file with the epoch number
        every_n_epochs=log_every,  # Set to save every 10 epochs
        save_top_k=-1,  # This is set to keep all such checkpoints, adjust as needed
        save_weights_only=False,
    )

    # Save the best model based on the lowest validation loss
    checkpoint_callback_best_val_loss = ModelCheckpoint(
        dirpath=dirpath,
        filename="loss-{epoch}",  
        monitor="val_L2loss", 
        mode="min", 
        save_top_k=2,
        save_weights_only=True,
    )
    # Save the best model based on the highest Percentage of Correct Keypoints(PCK)
    checkpoint_callback = ModelCheckpoint(
        dirpath=dirpath,
        filename="pck10-{epoch}",  
        monitor="val_pck_per_image10", 
        mode="max",  
        save_top_k=2, 
        save_weights_only=True,
    )

    checkpoint_callback_best_pck05 = ModelCheckpoint(
        dirpath=dirpath,
        filename="pck05-{epoch}",  
        monitor="val_pck_per_image05", 
        mode="max",  
        save_top_k=2, 
        save_weights_only=True,
    )

    checkpoint_callback_best_pck15 = ModelCheckpoint(
        dirpath=dirpath,
        filename="pck15-{epoch}",  
        monitor="val_pck_per_image15", 
        mode="max",  
        save_top_k=2, 
        save_weights_only=True,
    )

    early_stopping_callback = EarlyStopping(
        monitor="val_loss", patience=patience, verbose=True, mode="min"
    )

    # Configure the wandb logger instead
    logger = WandbLogger(project="MambaMatcher", log_model=False)

    # COnfigure profiler
    profiler = AdvancedProfiler(dirpath="/home/wookiekim/neurips24/mambamatcher", filename="profiler_results.prof") #SimpleMemoryProfiler()

    # Set up the trainer

    trainer = pl.Trainer(
        fast_dev_run=debug,  # Set to True for a quick run
        max_epochs=max_epochs,
        val_check_interval=val_check_interval,  # Set to validate every epoch
        accelerator="gpu",  # Use GPU for training
        strategy="ddp_find_unused_parameters_true" if devices > 1 else "auto",
        devices=find_usable_cuda_devices(devices),
        logger=logger,
        profiler=profiler if debug else None,
        callbacks=[
            checkpoint_callback,
            checkpoint_callback_best_val_loss,
            checkpoint_callback_best_pck05,
            checkpoint_callback_best_pck15,
        ],
        enable_model_summary=True,
        enable_progress_bar=True,
        enable_checkpointing=True,
        precision='bf16-mixed'
    )
    return trainer
