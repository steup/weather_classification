#!/usr/bin/env python3

import rospy
from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage
from weather_classifier_node.msg import Weather
import numpy as np
import torch

model = torch.load('catkin_ws/src/weather_classifier_node/Data/Checkpoint/epoch=12-val_acc=0.90225-train_acc=0.87.ckpt')
model.eval()

def image_listener_callback(data):

    if data.header.seq % 3 == 0:
        rospy.loginfo("I heard %s", data.header)
        t_arr = torch.from_numpy(np.fromstring(data.data, np.uint8))
        print(t_arr)
        result = model(t_arr)
        pub.publish(result)
    else:
        pass

def image_listener():
    global pub
    rospy.init_node('weather_classifier_node', anonymous=True)
    rospy.Subscriber('/pylon_camera_node/image_raw/compressed', CompressedImage, image_listener_callback)
    pub = rospy.Publisher('/weather_classifier_node/result', Weather, queue_size=3)
    rospy.spin()

if __name__ == '__main__':
    try:
        image_listener()
    except rospy.ROSInterruptException:
        pass
