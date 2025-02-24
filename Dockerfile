# Use the official ROS Noetic full desktop image as the base image
FROM osrf/ros:noetic-desktop-full

# Set environment variables inside the container
ARG USERNAME=ros_container
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# Create a new user
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd -s /bin/bash --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && mkdir /home/${USERNAME}/.config && chown ${USER_UID}:${USER_GID} /home/${USERNAME}/.config

# Update and install necessary packages
RUN apt-get update && apt-get install -y \
    htop \
    nano \
    python3-pip \
    sudo \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Get the dependencies and install them
COPY ./dependencies/requirements.txt /home/ros_container/dependencies/requirements.txt

RUN pip install --upgrade pip \
    && pip install -r /home/ros_container/dependencies/requirements.txt

# Add the user to the sudoers list
RUN apt-get update && apt-get install -y \
    && echo ${USERNAME} ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME} \
    && rm -rf /var/lib/apt/lists/*

# Copy the entrypoint script
COPY entrypoint.sh /home/ros_container/entrypoint.sh
RUN chmod +x /home/ros_container/entrypoint.sh

# Set the working directory
WORKDIR /home/ros_container/

# Source the ROS setup script
RUN echo "source /opt/ros/noetic/setup.bash" >> /home/${USERNAME}/.bashrc

ENTRYPOINT ["/home/ros_container/entrypoint.sh"]

# Set the default command to get a terminal
CMD ["bash"]

# Set the user
USER $USERNAME