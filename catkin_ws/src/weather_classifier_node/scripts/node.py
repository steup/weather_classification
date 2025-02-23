#!/usr/bin/env python3

import rospy
from std_msgs.msg import String
from sensor_msgs.msg import CompressedImage
from weather_classifier_node.msg import Weather
import numpy as np
import cv2 as cv

def image_listener_callback(data):
    rospy.loginfo("I heard %s", data.header)
    np_arr = np.fromstring(data.data, np.uint8)
    image_np = cv.imdecode(np_arr, cv.IMREAD_COLOR)
    
    # Process the image (dummy processing for example)
    processed_image = cv.cvtColor(image_np, cv.COLOR_BGR2GRAY)
    
    # Publish the result
    result = "Processed image shape: {}".format(processed_image.shape)
    pub.publish(result)

def image_listener():
    global pub
    rospy.init_node('weather_classifier_node', anonymous=True)
    rospy.Subscriber('/pylon_camera_node/image_raw/compressed', CompressedImage, image_listener_callback)
    pub = rospy.Publisher('/weather_classifier_node/result', String, queue_size=10)
    rospy.spin()

if __name__ == '__main__':
    try:
        image_listener()
    except rospy.ROSInterruptException:
        pass
