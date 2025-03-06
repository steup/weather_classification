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
        """ 
        This continues to be a Docstring
        """
        rospy.loginfo_once("[Weather] Image Callback")
        if image_msg.header.seq % 4 == 0:
            
            cv_image = self._bridge.imgmsg_to_cv2(image_msg, desired_encoding='rgb8')
            tensor = torch.from_numpy(cv_image).permute((2, 0, 1)).float()
            tensor = self._transforms(tensor)

            with torch.inference_mode(): # 6.4 ms aus RTX 4060 TI
                result = self._model(tensor.unsqueeze(0).to(self._device))

            result = softmax(result, dim=1)
            result = result.cpu().numpy()
            torch.cuda.empty_cache()

            weather_msg = Weather()
            weather_msg.header = image_msg.header

            weather_msg.clear_probability  = result[0][0].item()
            weather_msg.cloudy_probability = result[0][1].item()
            weather_msg.foggy_probability  = result[0][2].item()
            weather_msg.night_probability  = result[0][3].item()
            weather_msg.rainy_probability  = result[0][4].item()
            weather_msg.snowy_probability  = result[0][5].item()

            weather_msg.class_index        = self.classes.index(self.classes[np.argmax(result)])
            weather_msg.class_name         = self.classes[np.argmax(result)]

            rospy.loginfo("I guess it is %s, Classnumber is %s", weather_msg.class_name, weather_msg.class_index)
            # rospy.loginfo(weather_msg)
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
