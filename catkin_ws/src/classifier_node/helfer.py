#!/usr/bin/env python3

from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
from torchmetrics import ConfusionMatrix
from sklearn.metrics import confusion_matrix
import seaborn as sn
import pandas as pd


def printer():
    print("42 ist eine Zahl")

def Dataset_Summary(dataset):
    print("-----Dataset_Summary-----\n")
    print("Name:" + str(dataset) + "\n")
    print("Classes:" + str(dataset.classes) + "\n")
    print("-------------------------")

def plot_confusion_matrix(model, confusion_matrix, class_names):
    plt.figure(figsize=(10, 8))  # Set figure size to accommodate the color bar
    ax = sns.heatmap(confusion_matrix, cmap="viridis",annot=True, fmt=".2f", xticklabels=class_names, yticklabels=class_names, square=True)
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([0, confusion_matrix.max()])  # Set color bar ticks to match the range of values in the confusion matrix
    cbar.set_ticklabels(['Low', 'High'])  # Replace tick labels if needed
    plt.title('Confusion Matrix for '+ str(model.name) + '\n')
    plt.ylabel('True Labels')
    plt.xlabel('Predicted Labels')
    # plt.show()

def create_confusion_matrix(model, dataloader):
    try:
        device = next(model.parameters()).device
    except:
        device="cuda:0"
    num_classes = len(dataloader.dataset.classes)
    confusion_matrix = ConfusionMatrix(task="multiclass", num_classes=num_classes).to(device)

    model.eval()  # Set model to evaluation mode

    with torch.no_grad():  # Disable gradient calculation
        for batch in dataloader:
            inputs, labels = batch
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            # Update confusion matrix
            confusion_matrix.update(preds, labels)

    cm = confusion_matrix.compute()
    cm_percent_per_row = cm.float() / cm.sum(dim=1, keepdim=True) * 100
    print(f"Prozent pro Reihe richtig({model.name}): {cm_percent_per_row}")
    return cm_percent_per_row

def generate_confmat_plot(model, dataloader):
    hubert = create_confusion_matrix(model, dataloader)
    class_names = dataloader.dataset.classes

    try:
        plot_confusion_matrix(model, hubert.cpu().numpy(), class_names)
        return
    except:
        pass

    try:
        plot_confusion_matrix(model, hubert.numpy(), class_names)
        return
    except:
        pass    

