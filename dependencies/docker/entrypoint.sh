#!/bin/bash
source /opt/ros/noetic/setup.bash
source /home/ros_container/catkin_ws/devel/setup.bash
echo "source /opt/ros/noetic/setup.bash" >> /home/ros_container/.bashrc
echo "source /home/ros_container/catkin_ws/devel/setup.bash" >> /home/ros_container/.bashrc
roscore