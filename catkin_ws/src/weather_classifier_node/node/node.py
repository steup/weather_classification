#!/usr/bin/env python3

import torch
import torchvision.transforms.v2 as transform_lib
import torch.nn.functional as F
import numpy as np
import rospy
import cv2
import io
from torch.nn.functional import softmax
import PIL
import time

from sensor_msgs.msg import CompressedImage
from sensor_msgs.msg import Image
from weather_classifier_node.msg import Weather

def init_node():
    # init_node.subscriber_topic = "/bob/image_raw/compressed" 
    # init_node.ImageType = Image
    init_node.ImageType = CompressedImage
    # init_node.subscriber_topic = "/pylon_camera_node/image_raw/compressed"
    init_node.subscriber_topic = "/pylon_camera_node_front/image_raw/compressed"
    #
    init_node.publisher_topic = "/weather_classifier_node/result"
    init_node.queue_size = 3
    #
    init_node.device = "cuda" if torch.cuda.is_available() else "cpu"
    init_node.net = torch.jit.load('/home/ros_container/catkin_ws/src/weather_classifier_node/node/my_model.pt', map_location=init_node.device)
    init_node.net.eval()
    init_node.transforms = transform_lib.Compose([
        transform_lib.Resize(size=(256,256)),                              
        transform_lib.RandomApply(transforms=[transform_lib.RandomAutocontrast(p=1)], p=1), 
         transform_lib.ToDtype(torch.float32, scale = True),     
    ])
    
def image_listener_callback(data):
    """ 
    This is a Docstring
    """
    if data.header.seq % 20 == 0:
        classes = ['clear', 'cloudy', 'foggy', 'night','rainy', 'snowy']
        rospy.loginfo("I heard %s", data.header)

        if init_node.ImageType == CompressedImage:
            try:
                np_arr = np.frombuffer(data.data, np.uint8, count=-1)
                np_arr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                np_arr = np.stack((np_arr[:,:,2],np_arr[:,:,1],np_arr[:,:,0]), axis=2) #tauschen der Farbkanäle
            except Exception as e:
                rospy.logerr("Error converting image: %s", str(e))
            #
            tensor = np.copy(np_arr)
            tensor = torch.tensor(tensor).permute(2, 0, 1).float()
            tensor = init_node.transforms(tensor)
            #
        else:
            np_arr = np.frombuffer(data.data, np.uint8)
            np_arr = np_arr.reshape((data.height, data.width, 3))
            np_arr = np.stack((np_arr[:,:,2],np_arr[:,:,1],np_arr[:,:,0]), axis=2) #tauschen der Farbkanäle
            tensor = np.copy(np_arr)
            tensor = torch.from_numpy(tensor)
            tensor = torch.permute(tensor, (2, 0, 1)).float()
            tensor = init_node.transforms(tensor)
        #
        with torch.inference_mode(): # 6.4 ms aus RTX 4060 TI
            result = init_node.net(tensor.unsqueeze(0).to(init_node.device))
        #
        result = softmax(result, dim=1)
        result = result.cpu().numpy()
        torch.cuda.empty_cache()
        #
        weather_msg = Weather()
        weather_msg.Header.stamp = rospy.Time.now() 
        weather_msg.Header.frame_id = "weather_classifier"
        #
        weather_msg.ClearProbability  = result[0][0].item()
        weather_msg.CloudyProbability = result[0][1].item()
        weather_msg.FoggyProbability  = result[0][2].item()
        weather_msg.NightProbability  = result[0][3].item()
        weather_msg.RainyProbability  = result[0][4].item()
        weather_msg.SnowyProbability  = result[0][5].item()
        #
        weather_msg.Class             = classes.index(classes[np.argmax(result)])
        weather_msg.ClassName         = classes[np.argmax(result)]
        #
        rospy.loginfo("I guess it is %s, Classnumber is %s", weather_msg.ClassName, weather_msg.Class)
        rospy.loginfo(weather_msg)
        image_listener.pub.publish(weather_msg)
    else:
        pass

def image_listener():
    rospy.init_node('weather_classifier_node', anonymous=True)
    rospy.Subscriber(init_node.subscriber_topic, init_node.ImageType, image_listener_callback)
    image_listener.pub = rospy.Publisher(init_node.publisher_topic, Weather, queue_size=init_node.queue_size)
    rospy.spin()

if __name__ == '__main__':
    init_node()
    try:
        image_listener()
    except rospy.ROSInterruptException:
        pass
