# 俯视机械臂视觉输出：左右塔顶上表面中心（相机光学系，单位米）及左右地面物块摆放状况编号。
std_msgs/Header header

# 图像采集时间戳（纳秒，与 header.stamp 一致，取代表帧深度图时间戳）
int64 timestamp_ns

# 1. 左右两个塔顶上表面中心坐标（相对于相机光学坐标系：X向右、Y向下、Z向前，单位：m）
bool left_top_valid
geometry_msgs/Point left_top_center
geometry_msgs/Vector3 left_top_normal
bool right_top_valid
geometry_msgs/Point right_top_center
geometry_msgs/Vector3 right_top_normal

# 2. 左右两个物块在地面的摆放状况（默认状态常量，具体数字可在 configs/arm_vision.yaml 自定义）
uint8 STATE_UNKNOWN=0
uint8 STATE_TOP_RED_ONLY=1
uint8 STATE_TOP_BLUE_ONLY=2
uint8 STATE_TOP_SPLIT_RED_LEFT=3
uint8 STATE_TOP_SPLIT_BLUE_LEFT=4
uint8 STATE_TOP_SPLIT_RED_UP=5
uint8 STATE_TOP_SPLIT_BLUE_UP=6
uint8 STATE_BLOCK_RED=7
uint8 STATE_BLOCK_BLUE=8
uint8 left_block_state 0
uint8 right_block_state 0

# 3. 辅助诊断字段
bool left_block_valid
bool right_block_valid
float32 left_top_confidence
float32 right_top_confidence
string left_block_label
string right_block_label
string status_text
