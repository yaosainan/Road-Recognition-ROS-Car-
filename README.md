# ai_control

基于 ROS 的智能小车控制系统,集成底盘控制与 OpenCV / YOLOv5 视觉检测。

## 项目演示

<p align="center">
  <img src="images/sign_recognition.png" alt="标志牌识别图" width="500"/>
  <br/>
  <em>标志牌识别效果</em>
</p>

<p align="center">
  <img src="images/data_augmentation.png" alt="数据增强图" width="500"/>
  <br/>
  <em>数据增强示例</em>
</p>

<p align="center">
  <img src="images/trajectory_recognition.png" alt="轨迹巡线图" width="500"/>
  <br/>
  <em>轨迹巡线效果</em>
</p>

## 项目结构

```
ai_control/
└── src/
    ├── chassis_control/        # 底盘控制(C++)
    │   ├── include/            # 头文件
    │   ├── src/                # 源代码 (chassis.cpp, Quaternion_Solution.cpp)
    │   └── launch/             # ROS launch 文件
    │
    └── opencv_detection/       # 视觉检测(Python)
        └── scripts/            # 检测脚本
            ├── main.py / new_main.py / new_main_2.py   # 主程序
            ├── ai_yolov5.py                             # YOLOv5 推理
            ├── yolov5_det_trt.py                        # TensorRT 加速版
            ├── hsv*.py                                  # HSV 颜色检测
            ├── opencv_line.py                           # 巡线检测
            └── servo_pd.py                              # 舵机 PD 控制
```

## 环境依赖

- Ubuntu 18.04 / 20.04
- ROS Melodic / Noetic
- Python 3.6+
- OpenCV
- (可选)CUDA + TensorRT(用于 YOLOv5 加速推理)

## 编译与运行

在工作空间根目录打开终端,依次执行:

```bash
# 1. 编译
catkin_make

# 2. 给 Python 脚本加可执行权限
cd src/opencv_detection/scripts
sudo chmod +x new_main.py

# 3. 如果提示串口没有权限
sudo chmod 777 /dev/ttyACM0

# 4. 配置环境变量(在 ~/.bashrc 中添加)
echo "source ~/your_workspace_path/devel/setup.bash" >> ~/.bashrc
source ~/.bashrc

# 5. 启动程序
roslaunch chassis_control new_car.launch
```

## 关于模型权重

YOLOv5 的模型权重文件(`best.wts`、`best.engine`)体积较大,未上传至本仓库。
请自行训练或单独获取后,放置到 `src/opencv_detection/scripts/2025/` 或 `src/opencv_detection/scripts/shuju/` 目录下。

## 版本

ai_control FULL 3.0
