#!/usr/bin/env python3

import torch
import torchvision 
import torchvision.transforms.v2 as transform_lib
import json
import numpy as np
import rospy
from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage

from weather_classifier_node.msg import Weather
from src.weather_classifier_node.Data.NetworkModules.Lit_convnext_base import Lit_convnext_base

def init_net():
    init_net.device = "cuda" if torch.cuda.is_available() else "cpu"

        #Hyperparameter des neuronalen Netzes laden
    with open('/home/benji/ros_noetic_weatherclassifier/catkin_ws/src/weather_classifier_node/Data/Hyperparams/hyperparams_convnext_base.json') as f:
        daten = json.load(f)

    LEARNING_RATE=daten["LEARNING_RATE"]
    MOMENTUM=daten["MOMENTUM"]
    WEIGHT_DECAY=daten["WEIGHT_DECAY"]
    LR_SCHEDULER_FACTOR=daten["LR_SCHEDULER_FACTOR"]
    OPT_PATIENCE=daten["OPT_PATIENCE"]
    DROPOUT_RATE=daten["DROPOUT"]

    checkpoint_path = '~/ros_noetic_weatherclassifier/catkin_ws/src/weather_classifier_node/Data/Checkpoint/epoch=12-val_acc=0.90225-train_acc=0.87.ckpt'

    init_net.net = Lit_convnext_base.load_from_checkpoint(checkpoint_path, 
                                                                    strict=False,
                                                                    lr=LEARNING_RATE,
                                                                    num_classes=6,
                                                                    momentum = MOMENTUM,
                                                                    weight_decay = WEIGHT_DECAY,
                                                                    lr_scheduler_factor=LR_SCHEDULER_FACTOR,
                                                                    patience=OPT_PATIENCE,
                                                                    dropout_rate=DROPOUT_RATE
                                                                    )
    init_net.net.eval()

    init_net.transforms = transform_lib.Compose([
        transform_lib.Resize(size=(256,256)),                              
        transform_lib.RandomApply(transforms=[transform_lib.RandomAutocontrast(p=1)], p=1),    
        torchvision.transforms.functional.pil_to_tensor,
        transform_lib.ToDtype(torch.float32, scale = True),
    ])
    
def image_listener_callback(data):
    if data.header.seq % 5 == 0:
        rospy.loginfo("I heard %s", data.header)
        t_arr = torch.from_numpy(np.fromstring(data.data, np.uint8))
        t_arr = init_net.transforms(t_arr)

        with torch.inference_mode():
            result = init_net.net(t_arr.unsqueeze(0).to(init_net.device))

        classes = ['clear', 'cloudy', 'foggy', 'rainy', 'snowy', 'sunny']
        result = result.cpu().numpy()
        print([result[0][i].item() for i in range(6)])
        print(classes[np.argmax(result)])
        print(classes.index(classes[np.argmax(result)]))
        torch.cuda.empty_cache()

        # Custom message befüllen!

        image_listener.pub.publish()
    else:
        pass

def image_listener():
    rospy.init_node('weather_classifier_node', anonymous=True)

    rospy.Subscriber('/pylon_camera_node/image_raw/compressed', CompressedImage, image_listener_callback)
    image_listener.pub = rospy.Publisher('/weather_classifier_node/result', Weather, queue_size=3)
    rospy.spin()

if __name__ == '__main__':
    init_net()
    try:
        image_listener()
    except rospy.ROSInterruptException:
        pass
