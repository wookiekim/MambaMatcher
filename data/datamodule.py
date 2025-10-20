from torch.utils.data import DataLoader, random_split
import pytorch_lightning as pl
from .download import load_dataset


class CorrespondenceDataModule(pl.LightningDataModule):
    def __init__(
        self,
        datapath,
        benchmark,
        batch_size=32,
        augment=False,
        featside=15,
        imside=240,
        nworker=16,
        thres="auto",
    ):
        super().__init__()
        self.datapath = datapath
        self.benchmark = benchmark

        self.batch_size = batch_size
        self.augment = augment
        self.imside = imside
        self.featside = featside
        self.nworker = nworker
        self.thres = thres

    def setup(self, stage=None):
        # Initialize datasets for training, validation, and test

        self.train_dataset = load_dataset(
            benchmark=self.benchmark,
            datapath=self.datapath,
            thres=self.thres,
            augment=self.augment,
            split="trn",
            imside=self.imside,
            featside=self.featside,
        )

        if self.benchmark == "pfpascal":
            self.val_dataset = load_dataset(
                benchmark=self.benchmark,
                datapath=self.datapath,
                thres=self.thres,
                augment=False,
                split="test",
                imside=self.imside,
                featside=self.featside,
            )
        else:
            self.val_dataset = load_dataset(
                benchmark=self.benchmark,
                datapath=self.datapath,
                thres=self.thres,
                augment=False,
                split="val",
                imside=self.imside,
                featside=self.featside,
            )

        self.test_dataset = load_dataset(
            benchmark=self.benchmark,
            datapath=self.datapath,
            thres=self.thres,
            augment=False,
            split="test",
            imside=self.imside,
            featside=self.featside,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.nworker,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, batch_size=self.batch_size, num_workers=self.nworker
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset, batch_size=self.batch_size, num_workers=self.nworker
        )
