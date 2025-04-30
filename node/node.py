#!/home/ez10/venv/torch2.4/bin/python3
####!/usr/bin/env python3


import rospy
import rospkg
from pathlib import Path

import torch
import torchvision.transforms.v2 as transform_lib
import torch.nn.functional as F
import numpy as np
import cv2
import io
from torch.nn.functional import softmax
import PIL
import time
from cv_bridge import CvBridge

# from sensor_msgs.msg import CompressedImage as Image
from sensor_msgs.msg import Image
from weather_classifier.msg import Weather

class WeatherClassifier:
    classes = ['clear', 'cloudy', 'foggy', 'night','rainy', 'snowy']

    def __init__(self):
        rospack = rospkg.RosPack()
        pkg_dir = Path(rospack.get_path("weather_classifier"))
        model_name = rospy.get_param("~weather_model")
        model_path = pkg_dir / "model" / model_name
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        rospy.loginfo(f"Loading {model_path} to {self._device}")
        self._model = torch.jit.load(model_path, map_location=self._device).eval()
    
        self._transforms = transform_lib.Compose([
            transform_lib.Resize(size=(256,256)),
            transform_lib.RandomApply(transforms=[transform_lib.RandomAutocontrast(p=1)], p=1), 
            transform_lib.ToDtype(torch.float32, scale = True),
        ])
        
        self._bridge = CvBridge()
        
        self._pub = rospy.Publisher("weather", Weather, queue_size=3)
        self._sub = rospy.Subscriber("image", Image, self.callback)

    
    
    def callback(self, image_msg):
        rospy.loginfo_once("[Weather] Image Callback")
        # We dont need to evaluate every image
        # weather isnt changing that fast
        if image_msg.header.seq % 10 == 0:
            cv_image = self._bridge.imgmsg_to_cv2(image_msg, desired_encoding='rgb8')
            tensor = torch.from_numpy(cv_image).permute((2, 0, 1)).float()
            tensor = self._transforms(tensor)

            with torch.inference_mode(): # 6.4 ms aus RTX 4060 TI
                result = self._model(tensor.unsqueeze(0).to(self._device))

            result = softmax(result, dim=1).cpu().numpy().squeez(0)

            weather_msg = Weather()
            weather_msg.header = image_msg.header

            clear, cloudy, foggy, night, rainy, snowy = result
            weather_msg.clear_probability  = clear
            weather_msg.cloudy_probability = cloudy
            weather_msg.foggy_probability  = foggy
            weather_msg.night_probability  = night
            weather_msg.rainy_probability  = rainy
            weather_msg.snowy_probability  = snowy

            weather_msg.class_index = np.argmax(result)
            weather_msg.class_name  = self.classes[weather_msg.class_index]

            rospy.loginfo_throttle(60, f"[Weather|Cls] Its {weather_msg.class_name}")
            self._pub.publish(weather_msg)
        else:
            pass

def main():
    rospy.init_node('weather_classifier_node', anonymous=True)
    node = WeatherClassifier()
    rospy.loginfo("[Weather] Startup :)")
    rospy.spin()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        pass
