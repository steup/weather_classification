import torch
import torch.nn as nn
import torch.nn.functional as F

from lightning.pytorch import LightningModule
from torchmetrics.functional import accuracy
from sklearn.metrics import classification_report



class Lit_parent(LightningModule):
    def __init__(self, lr, num_classes, momentum = 0.9, weight_decay = 1e-4, lr_scheduler_factor=0.1, patience=4, dropout_rate=0.5):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.train_loss = None
        self.train_acc = None
        self.test_preds = list()
        self.test_weather = list()
        self.val_preds = list()
        self.val_weather = list()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        image, weather = batch
        logits = self(image)
        loss = F.cross_entropy(logits, weather)
        preds = torch.argmax(logits, dim=1)
        acc = accuracy(preds, weather, task='multiclass', num_classes=self.num_classes)
        self.train_loss = loss
        self.train_acc = acc
        return loss

    def evaluate(self, batch, stage=None):
        image, weather = batch
        # print(f"Wetter: {weather}")
        logits = self(image)
        # print(f"Logits Shape: {logits.shape}")
        loss = F.cross_entropy(logits, weather)
        preds = torch.argmax(logits, dim=1)
        # print(f"Ausgabe Shape: {preds.unique()}")
        acc = accuracy(preds, weather, task='multiclass', num_classes=self.num_classes)
        optimizer = self.optimizers()
        if stage != "test":
            lr = optimizer.optimizer.param_groups[0]['lr']

        if stage:
            self.log(f"{stage}_loss", loss, prog_bar=True)
            self.log(f"{stage}_acc", acc, prog_bar=True)
            if stage != "test":
                self.log(f"lr", lr) 
        
    def validation_step(self, batch, batch_idx):
        self.evaluate(batch, "val")

        image, weather = batch
        logits = self(image)
        
        if self.trainer.max_epochs:
            max_epochs = self.trainer.max_epochs-1
        else: 
            max_epochs = 25

        if self.current_epoch%(max_epochs)==0:
            # Vorhersage (argmax) und echte Labels
            preds = torch.argmax(logits, dim=1)
            
            # Rückgabe der Loss und Labels
            
            self.val_weather.extend(weather.tolist())
            self.val_preds.extend(preds.tolist())
        
        else:
            self.val_weather=[]
            self.val_preds=[]

    def on_validation_epoch_end(self)->None:
        if self.val_weather:
            print(self.name)
            print(classification_report(self.val_weather, self.val_preds))

    def test_step(self, batch, batch_idx): #sammeln der prediction Labels 
        self.evaluate(batch, "test")

        image, weather = batch
        logits = self(image)
        
        # Vorhersage (argmax) und echte Labels
        preds = torch.argmax(logits, dim=1)
        
        # Rückgabe der Loss und Labels
        self.test_weather.extend(weather.tolist())
        self.test_preds.extend(preds.tolist())

    def configure_optimizers(self):                             # Pytorch Lightning überwacht Metrik und passt je nach Metrik an
        optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.hparams.lr,                                 # s.o. save_hyperparameters()
            momentum = self.hparams.momentum,
            # weight_decay = self.hparams.weight_decay,         # Weight Decay added
        )
        # 
        # return optimizer                                      # Hier Kommentieren, wenn lr-scheduling gewollt
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=self.hparams.lr_scheduler_factor,
            patience=self.hparams.patience
            )
        scheduler_dict = {
            "scheduler": scheduler,
            "interval": "epoch",
            "monitor": "val_loss"
        }
        return {"optimizer": optimizer, "lr_scheduler": scheduler_dict}
    
    def on_train_epoch_end(self) -> None:
        self.log("train_loss", self.train_loss)
        self.log("train_acc", self.train_acc)

        # Zugriff auf die Scheduler
        sch = self.lr_schedulers()

        # Überprüfen, ob der Scheduler vom Typ ReduceLROnPlateau ist
        if isinstance(sch, dict):
            scheduler = sch["scheduler"]
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                # Hier den richtigen Wert übergeben (z.B. den Verlust)
                val_loss = self.trainer.callback_metrics.get("val_loss")
                if val_loss is not None:
                    scheduler.step(val_loss.item())  # Umwandlung in einen Skalar
