# Header
#   uint32 seq  
#   time stamp
#   string frame_id
std_msgs/Header header

# Data
#   contains the calculated vertainties of the neural network for the weather classes 
float32 clear_probability
float32 cloudy_probability
float32 foggy_probability
float32 night_probability
float32 rainy_probability
float32 snowy_probability

# Predicted Class
#   number and string of the predicted weather class
#   the number is choosen after the given order in "Data" above
uint8 class_index
string class_name