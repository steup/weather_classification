import torch
import torch.nn as nn
import torchvision
from src.weather_classifier_node.Data.NetworkModules.Lit_Parent_Class import Lit_parent


class Lit_convnext_base(Lit_parent):
    def __init__(self, lr, num_classes, momentum = 0.9, weight_decay = 1e-4, lr_scheduler_factor=0.1, patience = 4, dropout_rate=0.5):
        super().__init__(lr, num_classes, momentum = 0.9, weight_decay = 1e-4, lr_scheduler_factor=0.1, patience = 4, dropout_rate=0.5)
        
        self.name = "convnext_base"    
        self.model = self.create_model()
        self.num_classes = num_classes
        self.learning_rate = lr

    def forward(self, x):
        return self.model(x)

    def create_model(self):
        # URSPRPÜNGLICHER AUFRUF
        model = torchvision.models.convnext_base(pretrained=True, num_classes=1000)
        model.classifier[2] =nn.Sequential(
                                            nn.Dropout(p=0.5, inplace=True), # p=self.hparams.dropout_rate
                                            nn.Linear(in_features = 1024, out_features=self.num_classes, bias = True)
                                            )
        
        for param in model.parameters():
            param.requires_grad = True

        for param in model.classifier.parameters():
            param.requires_grad = True

        return model