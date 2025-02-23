
# Header
#   uint32 seq  
#   time stamp
#   string frame_id
std_msgs/Header Header

# Data
#   contains the calculated vertainties of the neural network for the weather classes 
float32 ClearProbability
float32 CloudyProbability
float32 FoggyProbability
float32 NightProbability
float32 RainyProbability
float32 SnowyProbability

# Predicted Class
#   number and string of the predicted weather class
#   the number is choosen after the given order in "Data" above
uint8 Class
string ClassName