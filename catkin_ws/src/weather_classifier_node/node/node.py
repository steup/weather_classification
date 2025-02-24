#!/usr/bin/env python3

import torch
import torchvision 
import torchvision.transforms.v2 as transform_lib
import json
import numpy as np
import rospy
import sys 
from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage

sys.path.append("~/catkin_ws/src/weather_classifier_node/Data/NetworkModules/Lit_convnext_base")
from weather_classifier_node.msg import Weather
from weather_classifier_node.Data.NetworkModules.Lit_convnext_base import Lit_convnext_base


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
    """ 
    Callback Function for receiving image Data from Image-Topic
    Time-it Result: %%timeit -n5 -r5
    12.5 ms ± 330 μs
    """
    if data.header.seq % 5 == 0:
        classes = ['clear', 'cloudy', 'foggy', 'rainy', 'snowy', 'sunny']
        #
        rospy.loginfo("I heard %s", data.header)
        t_arr = torch.from_numpy(np.fromstring(data.data, np.uint8))
        t_arr = init_net.transforms(t_arr)

        with torch.inference_mode():
            result = init_net.net(t_arr.unsqueeze(0).to(init_net.device))

        result = result.cpu().numpy()
        print([result[0][i].item() for i in range(6)])
        print(classes[np.argmax(result)])
        print(classes.index(classes[np.argmax(result)]))
        torch.cuda.empty_cache()

        # Custom message befüllen
        weather_msg = Weather()
        weather_msg.header.stamp = rospy.Time.now() 
        weather_msg.header.frame_id = "weather_classifier"

        weather_msg.ClearProbability  = result[0][0].item()
        weather_msg.CloudyProbability = result[0][1].item()
        weather_msg.FoggyProbability  = result[0][2].item()
        weather_msg.NightProbability  = result[0][3].item()
        weather_msg.RainyProbability  = result[0][4].item()
        weather_msg.SnowyProbability  = result[0][5].item()

        weather_msg.Class             = classes[np.argmax(result)]
        weather_msg.ClassName         = classes.index(classes[np.argmax(result)])

        image_listener.pub.publish(weather_msg)
    else:
        pass

def image_listener():
    rospy.init_node('weather_classifier_node', anonymous=True)

    rospy.Subscriber('/pylon_camera_node/image_raw/compressed', CompressedImage, image_listener_callback)
    image_listener.pub = rospy.Publisher('/weather_classifier_node/result', Weather, queue_size=3)
    rospy.spin()

if __name__ == '__main__':
    sys.path.append("~/catkin_ws/src/weather_classifier_node/Data/NetworkModules/Lit_convnext_base")
    init_net()
    try:
        image_listener()
    except rospy.ROSInterruptException:
        pass
