# 单个吸盘抓取目标的类别状态、3D 顶面中心、偏航角与安全可吸开关（相机光学系，m / rad）
uint8 STATE_UNKNOWN=0
uint8 STATE_TOP_RED=1           # 200 mm 塔顶：纯红朝上（yaw_rad 在 [-pi/4, pi/4)）
uint8 STATE_TOP_BLUE=2          # 200 mm 塔顶：纯蓝朝上（yaw_rad 在 [-pi/4, pi/4)）
uint8 STATE_TOP_SPLIT=3         # 200 mm 塔顶：红蓝对半朝上（yaw_rad 在 [-pi, pi)，蓝->红方向）
uint8 STATE_BLOCK_RED=4         # 350 mm 纯红方块（yaw_rad 在 [-pi/4, pi/4)）
uint8 STATE_BLOCK_BLUE=5        # 350 mm 纯蓝方块（yaw_rad 在 [-pi/4, pi/4)）
uint8 state

geometry_msgs/Point center      # 吸盘吸附点/顶面物理中心 (x, y, z)，光学系，单位 m
float32 yaw_rad                 # 物块偏航角（光学系绕 +Z 轴右手定则，单位 rad）
bool graspable                  # 吸盘是否可安全吸附（中心完整、上方无遮挡、顶面未严重歪斜）
