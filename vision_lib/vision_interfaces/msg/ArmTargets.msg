# 俯视吸盘机械臂视觉输出（相机光学坐标系：X向右、Y向下、Z向前，单位：m / rad）
std_msgs/Header header

# 视野内地面物块列表（按可吸优先 -> X 从左到右排列）
ArmTarget[] targets

# 单行诊断摘要，方便现场排查
string status_text
