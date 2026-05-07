#include <chassis.h>
// #include <Quaternion_Solution.h>
int main(int argc, char  *argv[])
{
    setlocale(LC_ALL,"");
    ros::init(argc,argv,"chassis");
    turn_on_robot Robot_Control;
    
    Robot_Control.Control();
    
    return 0;
}


void turn_on_robot::Cmd_Vel_Callback(const geometry_msgs::Twist &twist)
{
  // ROS_INFO("jingru Cmd_Vel_Back");
  short  transition;  //intermediate variable //中间变量

  Send_Data.tx[0]=FRAME_HEADER; //frame head 0x7B //帧头0X7B

  transition=0;
  // transition = Mpu6050_Euler.pitch*1000;//发送解算好的pitch给32,放大1000倍
  // Send_Data.tx[1] = transition>>8; //pitch高八位
  // Send_Data.tx[2] = transition; //pitch低八位
  
  //The target velocity of the X-axis of the robot
  //机器人x轴的目标线速度
  transition=0;
  transition = twist.linear.x*1000; //将浮点数放大一千倍，简化传输
  Send_Data.tx[4] = transition;     //取数据的低8位
  Send_Data.tx[3] = transition>>8;  //取数据的高8位

  //The target velocity of the Y-axis of the robot
  //机器人y轴的目标线速度
  transition=0;
  transition = twist.linear.y*1000;
  Send_Data.tx[6] = transition;
  Send_Data.tx[5] = transition>>8;

  //The target angular velocity of the robot's Z axis
  //机器人z轴的目标角速度
  transition=0;
  transition = twist.angular.z*1000;
  Send_Data.tx[8] = transition;
  Send_Data.tx[7] = transition>>8;

  Send_Data.tx[9]=Check_Sum(9,SEND_DATA_CHECK); //For the BCC check bits, see the Check_Sum function //BCC校验位，规则参见Check_Sum函数
  Send_Data.tx[10]=FRAME_TAIL; //frame tail 0x7D //帧尾0X7D
  try
  {
    Stm32_Serial.write(Send_Data.tx,sizeof (Send_Data.tx)); //Sends data to the downloader via serial port //通过串口向下位机发送数据 
  }
  catch (serial::IOException& e)   
  {
    ROS_ERROR_STREAM("Unable to send data through serial port"); //If sending data fails, an error message is printed //如果发送数据失败，打印错误信息
  }
}


/**************************************
Date: January 28, 2021
Function: Data conversion function
功能: 数据转换函数
***************************************/
short turn_on_robot::IMU_Trans(uint8_t Data_High,uint8_t Data_Low)
{
  short transition_16;
  transition_16 = 0;
  transition_16 |=  Data_High<<8;   
  transition_16 |=  Data_Low;
  return transition_16;     
}
float turn_on_robot::Odom_Trans(uint8_t Data_High,uint8_t Data_Low)
{
  float data_return;
  short transition_16;
  transition_16 = 0;
  transition_16 |=  Data_High<<8;  //Get the high 8 bits of data   //获取数据的高8位
  transition_16 |=  Data_Low;      //Get the lowest 8 bits of data //获取数据的低8位
  data_return   =  (transition_16 / 1000)+(transition_16 % 1000)*0.001; // The speed unit is changed from mm/s to m/s //速度单位从mm/s转换为m/s
  return data_return;
}

bool turn_on_robot::Get_Sensor_Data()
{
    short transition_16=0; //Intermediate variable //中间变量
  uint8_t i=0,check=0, error=1,Receive_Data_Pr[1]; //Temporary variable to save the data of the lower machine //临时变量，保存下位机数据
  static int count; //Static variable for counting //静态变量，用于计数
  Stm32_Serial.read(Receive_Data_Pr,sizeof(Receive_Data_Pr)); //Read the data sent by the lower computer through the serial port //通过串口读取下位机发送过来的数据

  Receive_Data.rx[count] = Receive_Data_Pr[0]; //Fill the array with serial data //串口数据填入数组

  Receive_Data.Frame_Header = Receive_Data.rx[0]; //The first part of the data is the frame header 0X7B //数据的第一位是帧头0X7B
  Receive_Data.Frame_Tail = Receive_Data.rx[23];  //The last bit of data is frame tail 0X7D //数据的最后一位是帧尾0X7D

  if(Receive_Data_Pr[0] == FRAME_HEADER || count>0) //Ensure that the first data in the array is FRAME_HEADER //确保数组第一个数据为FRAME_HEADER
    count++;
  else 
  	count=0;
  if(count == 24) //Verify the length of the packet //验证数据包的长度
  {
    count=0;  //Prepare for the serial port data to be refill into the array //为串口数据重新填入数组做准备
    if(Receive_Data.Frame_Tail == FRAME_TAIL) //Verify the frame tail of the packet //验证数据包的帧尾
    {
      check=Check_Sum(22,READ_DATA_CHECK);  //BCC check passes or two packets are interlaced //BCC校验通过或者两组数据包交错

      if(check == Receive_Data.rx[22])  
      {
        error=0;  //XOR bit check successful //异或位校验成功
      }
      if(error == 0)
      {
        Receive_Data.EN=Receive_Data.rx[1]; //set aside //预留位
        Robot_Vel.X = Odom_Trans(Receive_Data.rx[2],Receive_Data.rx[3]); //Get the speed of the moving chassis in the X direction //获取运动底盘X方向速度
          
        Robot_Vel.Y = Odom_Trans(Receive_Data.rx[4],Receive_Data.rx[5]); //Get the speed of the moving chassis in the Y direction, The Y speed is only valid in the omnidirectional mobile robot chassis
                                                                          //获取运动底盘Y方向速度，Y速度仅在全向移动机器人底盘有效
        Robot_Vel.Z = Odom_Trans(Receive_Data.rx[6],Receive_Data.rx[7]); //Get the speed of the moving chassis in the Z direction //获取运动底盘Z方向速度   
          
        //MPU6050 stands for IMU only and does not refer to a specific model. It can be either MPU6050 or MPU9250
        //Mpu6050仅代表IMU，不指代特定型号，既可以是MPU6050也可以是MPU9250
        Mpu6050_Data.accele_x_data = IMU_Trans(Receive_Data.rx[8],Receive_Data.rx[9]);   //Get the X-axis acceleration of the IMU     //获取IMU的X轴加速度  
        Mpu6050_Data.accele_y_data = IMU_Trans(Receive_Data.rx[10],Receive_Data.rx[11]); //Get the Y-axis acceleration of the IMU     //获取IMU的Y轴加速度
        Mpu6050_Data.accele_z_data = IMU_Trans(Receive_Data.rx[12],Receive_Data.rx[13]); //Get the Z-axis acceleration of the IMU     //获取IMU的Z轴加速度
        Mpu6050_Data.gyros_x_data = IMU_Trans(Receive_Data.rx[14],Receive_Data.rx[15]);  //Get the X-axis angular velocity of the IMU //获取IMU的X轴角速度  
        Mpu6050_Data.gyros_y_data = IMU_Trans(Receive_Data.rx[16],Receive_Data.rx[17]);  //Get the Y-axis angular velocity of the IMU //获取IMU的Y轴角速度  
        Mpu6050_Data.gyros_z_data = IMU_Trans(Receive_Data.rx[18],Receive_Data.rx[19]);  //Get the Z-axis angular velocity of the IMU //获取IMU的Z轴角速度  
        // Linear acceleration unit conversion is related to the range of IMU initialization of STM32, where the range is ±2g=19.6m/s^2
        // 线性加速度单位转化，和STM32的IMU初始化的时候的量程有关,这里量程±2g=19.6m/s^2
        Mpu6050_Data.accele_x_data = Mpu6050_Data.accele_x_data / ACCEl_RATIO;
        Mpu6050_Data.accele_y_data = Mpu6050_Data.accele_y_data / ACCEl_RATIO;
        Mpu6050_Data.accele_z_data = Mpu6050_Data.accele_z_data / ACCEl_RATIO;
        //The gyroscope unit conversion is related to the range of STM32's IMU when initialized. Here, the range of IMU's gyroscope is ±500°/s
        //Because the robot generally has a slow Z-axis speed, reducing the range can improve the accuracy
        //陀螺仪单位转化，和STM32的IMU初始化的时候的量程有关，这里IMU的陀螺仪的量程是±500°/s
        //因为机器人一般Z轴速度不快，降低量程可以提高精度
        Mpu6050_Data.gyros_x_data =  Mpu6050_Data.gyros_x_data * GYROSCOPE_RATIO;
        Mpu6050_Data.gyros_y_data=  Mpu6050_Data.gyros_y_data * GYROSCOPE_RATIO;
        Mpu6050_Data.gyros_z_data =  Mpu6050_Data.gyros_z_data * GYROSCOPE_RATIO;

        //Get the battery voltage
        //获取电池电压
        transition_16 = 0;
        transition_16 |=  Receive_Data.rx[20]<<8;
        transition_16 |=  Receive_Data.rx[21];  
        Power_voltage = transition_16/1000+(transition_16 % 1000)*0.001; //Unit conversion millivolt(mv)->volt(v) //单位转换毫伏(mv)->伏(v)

        // ROS_INFO("%.2f",Power_voltage);
        //  ROS_INFO("%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x-%x",
        //                                       Receive_Data.rx[0], Receive_Data.rx[1],Receive_Data.rx[2],Receive_Data.rx[3],Receive_Data.rx[4],Receive_Data.rx[5],
        //                                       Receive_Data.rx[6],Receive_Data.rx[7],Receive_Data.rx[8],Receive_Data.rx[9],Receive_Data.rx[10],Receive_Data.rx[11],
        //                                       Receive_Data.rx[12],Receive_Data.rx[13],Receive_Data.rx[14],Receive_Data.rx[15],Receive_Data.rx[16],Receive_Data.rx[17],
        //                                       Receive_Data.rx[18],Receive_Data.rx[19],Receive_Data.rx[20],Receive_Data.rx[21],Receive_Data.rx[22],Receive_Data.rx[23]); 
        return true;

      }
      
    }

  }
  return false;


}


void turn_on_robot::Control()
{

  while(ros::ok())
  {
    if(true == Get_Sensor_Data())
    {

      
      // Quaternion_Solution(Mpu6050_Data.gyros_x_data,Mpu6050_Data.gyros_y_data,Mpu6050_Data.gyros_z_data,
                                                  //  Mpu6050_Data.accele_x_data,Mpu6050_Data.accele_y_data,Mpu6050_Data.accele_z_data );
      // ROS_INFO("q0:%.2f,q0:%.2f,q0:%.2f,q0:%.2f,pitch:%.2f,yaw:%.2f,roll:%.2f",
      //                                             Mpu6050_Euler.w,Mpu6050_Euler.x,Mpu6050_Euler.y,Mpu6050_Euler.z,
      //                                             Mpu6050_Euler.pitch,Mpu6050_Euler.yaw,Mpu6050_Euler.roll);
      // switch_publisher = n.advertise<std_msgs::UInt8>("switch",10);
    
    }

  ros::spinOnce();
  }

}

/**************************************
Date: January 28, 2021
Function: Serial port communication check function, packet n has a byte, the NTH -1 byte is the check bit, the NTH byte bit frame end.Bit XOR results from byte 1 to byte n-2 are compared with byte n-1, which is a BCC check
Input parameter: Count_Number: Check the first few bytes of the packet
功能: 串口通讯校验函数，数据包n有个字节，第n-1个字节为校验位，第n个字节位帧尾。第1个字节到第n-2个字节数据按位异或的结果与第n-1个字节对比，即为BCC校验
输入参数： Count_Number：数据包前几个字节加入校验   mode：对发送数据还是接收数据进行校验
***************************************/
unsigned char turn_on_robot::Check_Sum(unsigned char Count_Number,unsigned char mode)
{
  unsigned char check_sum=0,k;
  
  if(mode==0) //Receive data mode //接收数据模式
  {
   for(k=0;k<Count_Number;k++)
    {
     check_sum=check_sum^Receive_Data.rx[k]; //By bit or by bit //按位异或
     }
  }
  if(mode==1) //Send data mode //发送数据模式
  {
   for(k=0;k<Count_Number;k++)
    {
     check_sum=check_sum^Send_Data.tx[k]; //By bit or by bit //按位异或
     }
  }
  return check_sum; //Returns the bitwise XOR result //返回按位异或结果
}


turn_on_robot::turn_on_robot():Power_voltage(0)
{
    memset(&Robot_Vel,0,sizeof(Robot_Vel));
    memset(&Receive_Data,0,sizeof(Receive_Data));
    memset(&Send_Data,0,sizeof(Send_Data));
    memset(&Mpu6050_Data,0,sizeof(Mpu6050_Data));
    memset(&Mpu6050_Euler,0,sizeof(Mpu6050_Euler));

    ros::NodeHandle private_nh("~");
     //private_nh.param()入口参数分别对应：参数服务器上的名称  参数变量名  初始值
    private_nh.param<std::string>("usart_port_name",  usart_port_name,  "/dev/ttyACM0"); //固定串口号
    private_nh.param<int>        ("serial_baud_rate", serial_baud_rate, 115200); //和下位机通信波特率115200

    //voltage_publisher = n.advertise<std_msgs::Float32>("voltage",10);
    // pitch_publisher = n.advertise<std_msgs::Int16>("pitch",10);//只发送pitch就够了
    switch_publisher = n.advertise<std_msgs::UInt8>("switch",10);
    //订阅geometry_msgs/Twist中的数据 主题还是cmd_vel ,cmd_vel中的数据将由视觉识别节点发布
    cmd_vel_sub = n.subscribe("cmd_vel",100,&turn_on_robot::Cmd_Vel_Callback,this);

    ROS_INFO_STREAM("Data Ready----");

    try
    {
        Stm32_Serial.setPort(usart_port_name);
        Stm32_Serial.setBaudrate(serial_baud_rate);
        serial::Timeout outtime = serial::Timeout::simpleTimeout(1000);
        Stm32_Serial.setTimeout(outtime);
        Stm32_Serial.open();
    }
    catch (serial::IOException &e)
    {
        ROS_ERROR_STREAM("serial open failed!");
    }

    if (Stm32_Serial.isOpen())
    {

        ROS_INFO_STREAM("serial is opened");
    }

}
turn_on_robot::~turn_on_robot()
{
    //对象turn_on_robot结束前向下位机发送停止运动命令
    Send_Data.tx[0]=FRAME_HEADER;
    Send_Data.tx[1] = 0;  
    Send_Data.tx[2] = 0; 

     //The target velocity of the X-axis of the robot //机器人X轴的目标线速度 
    Send_Data.tx[4] = 0;     
    Send_Data.tx[3] = 0;  

    //The target velocity of the Y-axis of the robot //机器人Y轴的目标线速度 
    Send_Data.tx[6] = 0;
    Send_Data.tx[5] = 0;  

    //The target velocity of the Z-axis of the robot //机器人Z轴的目标角速度 
    Send_Data.tx[8] = 0;  
    Send_Data.tx[7] = 0;    
    Send_Data.tx[9]=Check_Sum(9,SEND_DATA_CHECK); //Check the bits for the Check_Sum function //校验位，规则参见Check_Sum函数
    Send_Data.tx[10]=FRAME_TAIL; 
    try
     {
      Stm32_Serial.write(Send_Data.tx,sizeof (Send_Data.tx)); //Send data to the serial port //向串口发数据  
    }
    catch (serial::IOException& e)   
    {
     ROS_ERROR_STREAM("析构函数数据发送失败"); //If sending data fails, an error message is printed //如果发送数据失败,打印错误信息
    }
    Stm32_Serial.close(); //Close the serial port //关闭串口  
    ROS_INFO_STREAM("串口关闭"); //Prompt message //提示信息

}