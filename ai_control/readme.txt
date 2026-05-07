在目录下打开终端依次输入
catkin_make
进去scripts文件夹输入
sudo chmod +x new_main.py
如果提示串口没有权限输入
sudo chmod 777 /dev/ttyACM0
在bashrc里面添加刷新环境变量的命令
启动程序命令
roslaunch chassis_control new_car.launch