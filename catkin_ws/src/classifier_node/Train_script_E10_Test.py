#!/usr/bin/env python

from imports import *

import helfer as h                          # eigene helfer funktionen

# NETZWERK IMPORTE (Lightning)
# Convnext

from network_modules.efficientnet.Lit_efficientnet_v2_s import Lit_efficientnet_v2_s        
from network_modules.convnext.Lit_convnext_small import Lit_convnext_small       
from network_modules.convnext.Lit_convnext_base import Lit_convnext_base
import torch.cuda       
   
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['figure.dpi'] = 300
import torch
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

# !!!!!! Unten noch den String ändern, wenn neues Skript erstellt! -> interesting_variable

# Prüfen ob arv-Liste lange genug
if len(list(sys.argv)) != 4:
        # 0 - Pfad des scriptes (immer da)
        # 1 - Trainingset
        # 2 - Netz, das trainiert werden soll
        # 3 - Experiment Ordner
        raise ValueError("Nicht genügend oder zu viele Argumente fürs Training")

set_to_train = list(sys.argv)[1]
net_to_train = "Lit_" + list(sys.argv)[2]
experiment   = list(sys.argv)[3] if sys.argv[3].strip() else "Allgemein"
# print(experiment)

torch.set_float32_matmul_precision('high')
p = int(time.time()*1000%9535490)
seed_everything(p)
print(f"Seed: {p}")

# HYPERPARAMS -----------------------------------------------------------------------------------------------------------------------
with open('/home/frees/Forschungsarbeit/aki-weather-detection/config/hyperparams_' + list(sys.argv)[2] +'.json' ) as f:
    daten = json.load(f)

BATCH_SIZE=daten["BATCH_SIZE"]
LEARNING_RATE=0.00001
MOMENTUM=0.8
WEIGHT_DECAY=daten["WEIGHT_DECAY"]
LR_SCHEDULER_FACTOR=0.5
MAX_EPOCHS=1000
OPT_PATIENCE=25
#
DROPOUT_RATE=daten["DROPOUT"]
#
interesting_variable = str('E10-Test')
#
NUM_WORKERS = 20
test = False
global CLASSES
CLASSES=[]

# EIGENE KLASSEN --------------------------------------------------------------------------------------------------------------------------

class choosen_dataset():
    def __init__(self, choice):
        self._name(choice)
        self.train_path = self.root + '/train'
        self.test_path = self.root + '/test'
        self.val_path = self.root + '/val'
    #   
    def _name(self, choice):
        stem = '/home/frees/Forschungsarbeit/aki-weather-detection/Datasets/'
        match choice:
            case "BDD100K":
                self.name = "BDD100K"
                self.root = stem + 'BDD100K'
                self.num_classes = 5
                return([self.name, self.num_classes])
            case "ACDC":
                self.name = "ACDC"
                self.num_classes = 5
                self.root = stem + '/ACDC/ImageFolder'
                return([self.name, self.num_classes])
            case "Galileo":
                self.name = "Galileo"
                self.num_classes = 3
                self.root = stem + 'Galileo_Dataset'
                return([self.name, self.num_classes])
            case "kaggle":
                self.name = "kaggle"
                self.num_classes = 3
                self.root = stem + 'kaggle_weather'
                return([self.name, self.num_classes])
            case "Cummulus":
                self.name = "Cummulus"
                self.num_classes = 7
                self.root = stem + 'CUMMULUS/data'
                return([self.name, self.num_classes])
    #
    def print(self):
        print(self.name)
        print(self.root)
#
def checkpoint_callback(model, dataset):
    # Für jede neue Trainerinstanz gibt es einen neuen Ordner -> mit Jobnamen in SLURM
    job = os.getenv("GOOD_ID")
    dirpath='/home/frees/Forschungsarbeit/aki-weather-detection/Results/' + experiment + '/' + model.name + '/' + dataset.name + '/' + str(job)
    if not os.path.exists(dirpath):
        os.makedirs(dirpath)
    if not os.path.exists(dirpath):
        os.makedirs(dirpath)
    #
    return ModelCheckpoint(
        monitor='val_acc',
        dirpath=dirpath,
        filename='{epoch}-{val_acc:.5f}-{train_acc:.2f}',
        auto_insert_metric_name=True,
        mode='max',
        #
        save_top_k=3,                  # save 3 best checkpoints
        save_last=True,                 # save last checkpoint
        every_n_epochs=1,              # save every 1 epochs
        every_n_train_steps=0,          
        # train_time_interval=0,
        )
#
def trainer(model, dataset, device):
    save_dir = '/home/frees/Forschungsarbeit/aki-weather-detection/Results/logs/'
    job = os.getenv("GOOD_ID")
    job = os.getenv("SLURM_JOB_ID") if len(str(job)) < 3 else os.getenv("GOOD_ID")
    return Trainer(
        accelerator=device,
        devices=1 if torch.cuda.is_available() else 48,         # limiting got iPython runs
        deterministic=False,                                    # for reproducing results 
        strategy="auto",
        accumulate_grad_batches=1, 
        check_val_every_n_epoch=1,
        max_epochs=MAX_EPOCHS,
        inference_mode=True,
        #checkpoint = torch.load(CKPT_PATH)
        logger=[CSVLogger(save_dir=save_dir+"csv_logs/"+experiment+"/"+ model.name + '_' + interesting_variable + '_' + str(job)),
                TensorBoardLogger(save_dir=save_dir+ "tb_logs/"+experiment+"/", name = model.name + '_' + interesting_variable + '_' + str(job)
                                   )],
        callbacks=[LearningRateMonitor(logging_interval="epoch"), checkpoint_callback(model, dataset)], # Ruft cb hier auf
        )

import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt

# MAIN-FUNKTION ---------------------------------------------------------------------------------------------------------------------------
def main():
    #
    # seed_everything(42, workers=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(str(torch.cuda.get_device_properties(0).uuid))
    #
    dataset = choosen_dataset(set_to_train)
    #
    test_transforms = transform_lib.Compose([
        transform_lib.Resize(size=(256,256)),                              
        transform_lib.RandomAutocontrast(p=1),    
        torchvision.transforms.functional.pil_to_tensor,
        transform_lib.ToDtype(torch.float32, scale = True),
    ])
    #
    test_set = torchvision.datasets.ImageFolder(root=dataset.test_path, transform=test_transforms)
    test_dl = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    #
    global CLASSES
    CLASSES = test_set.classes
    global NUM_CLASSES
    NUM_CLASSES = len(CLASSES)
    #
    match net_to_train:
        case _:
            # try:
                # net = globals()[net_to_train](
                #                                 lr=LEARNING_RATE,
                #                                 num_classes=NUM_CLASSES,
                #                                 momentum = MOMENTUM,
                #                                 weight_decay = WEIGHT_DECAY,
                #                                 lr_scheduler_factor=LR_SCHEDULER_FACTOR,
                #                                 patience=OPT_PATIENCE,
                #                                 dropout_rate=DROPOUT_RATE
                #                                 ) 
                                                # Dynamisches Abrufen der Klasse
            try: # get best Ckpt
                if "base" in net_to_train:
                    checkpoint_path = "/home/frees/Forschungsarbeit/aki-weather-detection/Results/E9:NetWeightFrozenClassifier/LR-Scheduled}/convnext_base/Cummulus/1271672_0/epoch=27-val_acc=0.86845-train_acc=0.95.ckpt"
                elif "small" in net_to_train:
                    checkpoint_path = "/home/frees/Forschungsarbeit/aki-weather-detection/Results/E9:NetWeightFrozenClassifier/LR-Scheduled}/convnext_small/Cummulus/1271677_1/epoch=33-val_acc=0.86820-train_acc=0.97.ckpt"
                elif "efficie" in net_to_train:
                    checkpoint_path = "/home/frees/Forschungsarbeit/aki-weather-detection/Results/E9:NetWeightFrozenClassifier/LR-Scheduled}/efficientnet_v2_s/Cummulus/1271675_2/epoch=57-val_acc=0.86192-train_acc=0.97.ckpt"
                else:
                    print(f"Fehler Klasse {net_to_train} nicht als Checkpoint gefunden!")
                    sys.exit(1)
                #
                print("loading checkpoint")
                print(checkpoint_path)
                net = globals()[net_to_train].load_from_checkpoint(checkpoint_path, 
                                                                   strict=False,
                                                                   lr=LEARNING_RATE,
                                                                   num_classes=NUM_CLASSES,
                                                                   momentum = MOMENTUM,
                                                                   weight_decay = WEIGHT_DECAY,
                                                                   lr_scheduler_factor=LR_SCHEDULER_FACTOR,
                                                                   patience=OPT_PATIENCE,
                                                                   dropout_rate=DROPOUT_RATE
                                                                   ) 
                print("done")
            except KeyError:
                print(f"Fehler: Klasse '{net_to_train}' existiert nicht.")
                sys.exit(1)
            trainer_net = trainer(net, dataset, device)
            trainer_net.test(net, test_dl)         # gibt ein Dictonary zurück
            return(net, checkpoint_path, test_dl)

if __name__ == "__main__":
    net, checkpoint_path, test_dl = main()
    # print(net.test_preds)
    # print(net.test_weather)

    # print("Generating Confusion Matrix 1")
    # importlib.reload(h)
    # h.generate_confmat_plot(net, test_dl)
    # plt.savefig(net.name + "-" + str(os.getenv("SLURM_JOB_ID")) + ".png")

    # pic = make_grid(torch.cat(net.bilder, dim=0)[:64], nrow=8)
    # save_image(pic, net.name + "-" +str(os.getenv("SLURM_JOB_ID"))+"-"+"Bilder-Beispiel-Fehlklassifiziert-wolkiges-als-clear.png")

    # plt.show()
    # plt.savefig(net.name + "-" + str(os.getenv("SLURM_JOB_ID")) + "-2" + ".png")
    print(f"generate Classification report {net.name}")
    print(classification_report(net.test_weather, net.test_preds, target_names=CLASSES))