#!/usr/bin/env python3

import torch
import torchvision.transforms.v2 as transform_lib
import torch.nn.functional as F
import numpy as np
import rospy
import cv2
from torch.nn.functional import softmax

from sensor_msgs.msg import CompressedImage
from weather_classifier_node.msg import Weather


def init_net():
    init_net.device = "cuda" if torch.cuda.is_available() else "cpu"
    init_net.net = torch.jit.load('/home/ros_container/catkin_ws/src/weather_classifier_node/node/my_model.pt', map_location=init_net.device)
    init_net.net.eval()
    init_net.transforms = transform_lib.Compose([
        transform_lib.Resize(size=(256,256)),                              
        transform_lib.RandomApply(transforms=[transform_lib.RandomAutocontrast(p=1)], p=1),    
    ])
    
def image_listener_callback(data):
    """ 
    This is a Docstring
    """
    if data.header.seq % 10 == 0:
        classes = ['clear', 'cloudy', 'foggy', 'rainy', 'snowy', 'sunny']
        rospy.loginfo("I heard %s", data.header)

        try:
            np_arr = np.frombuffer(data.data, np.uint8)
            image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception as e:
            rospy.logerr("Error converting image: %s", str(e))

        tensor = torch.tensor(image).permute(2, 0, 1).float()
        tensor = tensor / 255.0
        t_arr = init_net.transforms(tensor)

        with torch.inference_mode(): # 6.4 ms aus RTX 4060 TI
            result = init_net.net(t_arr.unsqueeze(0).to(init_net.device))
        
        result = softmax(result, dim=1)
        result = result.cpu().numpy()
        torch.cuda.empty_cache()

        weather_msg = Weather()
        weather_msg.Header.stamp = rospy.Time.now() 
        weather_msg.Header.frame_id = "weather_classifier"

        weather_msg.ClearProbability  = result[0][0].item()
        weather_msg.CloudyProbability = result[0][1].item()
        weather_msg.FoggyProbability  = result[0][2].item()
        weather_msg.NightProbability  = result[0][3].item()
        weather_msg.RainyProbability  = result[0][4].item()
        weather_msg.SnowyProbability  = result[0][5].item()

        weather_msg.Class             = classes.index(classes[np.argmax(result)])
        weather_msg.ClassName         = classes[np.argmax(result)]

        rospy.loginfo("I guess it is %s, Classnumber is %s", weather_msg.ClassName, weather_msg.Class)
        image_listener.pub.publish(weather_msg)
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
