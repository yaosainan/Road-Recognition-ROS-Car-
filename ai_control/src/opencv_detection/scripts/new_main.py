#! /usr/bin/env python3


import sys
import os

path = os.path.abspath(".")
sys.path.insert(0, path + "/src/opencv_detection/scripts")
import threading
import rospy
import numpy as np
import cv2
import time
import ctypes
from std_msgs.msg import UInt8
from geometry_msgs.msg import Twist
from ai_yolov5 import YoLov5TRT, draw_rerectangle, get_max_area
from playsound import playsound
# 需要保留的颜色的阈值
# 使用hsv.py获取
H_min = 24
H_max = 85
S_min = 70  # 78   46反光调小，但是会把其他识别成线
S_max = 255
V_min = 60
V_max = 255
# 变道时红色边线阈值
H_min_2 = 160
H_max_2 = 200
S_min_2 = 100  # 78   46反光调小，但是会把其他识别成线
S_max_2 = 255
V_min_2 = 60
V_max_2 = 255

HSV_Threshold = {'red_line': {'L': np.array([160, 100, 60]), 'H': np.array([200, 255, 255])},  # 红线
                 'crossing': {'L': np.array([80, 0, 200]), 'H': np.array([120, 40, 255])},  # 人行道
                 'yellow': {'L': np.array([20, 0, 50]), 'H': np.array([50, 200, 255])},  # 黄虚线
                 'green': {'L': np.array([48, 89, 50]), 'H': np.array([93, 255, 255])},  # 绿灯50
                 'red': {'L': np.array([160, 100, 60]), 'H': np.array([200, 255, 255])}, }  # 红灯
# RGB_Threshold = {
#                 'green': {'L': np.array([50, 54, 40]), 'H': np.array([90, 255, 255])}, # 绿灯
#                 'red': {'L': np.array([150, 90, 40]), 'H': np.array([180, 190, 255])}, # 红灯  255 73 134
#                 }

# R_min = 0
# G_min = 56
# B_min = 0
# R_max =48
# G_max =255
# B_max =255
# 霍夫变换参数
rho = 1
theta = np.pi / 180
# 检测一条直线所需最少的曲线交点。
threshold = 50
# 线的最小长度。比这短的线段被拒绝
min_line_lenght = 40
# 线段之间的最大允许间隙，将它们视为一条线。
max_line_gap = 20
# 斜率限制
slope_max = 3.0  ##2.7
slope_min = 0.3

start_cnt = 0
road_width = 0  # 路宽

side_walk_flag = True  # 人行道状态
speed_limit_flag = True  # 限速状态
speed_flag = True  # 解除限速状态
turn_flag = True  # 转弯是否完成
turn_flag_2 = True
turn_flag_3 = True
turn_left_flag = True  # 左转状态
turn_right_flag = True  # 右转
speed_4_flag = False  # 控制限速
clean_flag = True

change_flag = True  # 变道
# change_add_flag = True
change_flag_2 = False  # 变道左右边线筛选
change_flag_3 = True
change_flag_4 = True
change_flag_5 = True

clean_right_flag = True  # 限速右边线清理
clean_flag_2 = True
red_light_flag = True  # 红灯标志
red_light_area = 0  # 红灯面积
green_light_flag = True  # 绿灯标志
green_light_area = 0  # 绿灯面积
traffic_flag = True  # 红绿灯状态
traffic_flag_2 = True
danger_flag = True
danger_flag_2 = True
danger_flag_3 = True
danger_flag_4 = True
cone_flag = True
audio_played = False
stop_time = [-1, -1]
change_time = [0, 0]
turn_time = [-1, -1]
clean_time = [0, 0]
traffic_time = [0, 0]
danger_time = [0, 0]
side_time = [0, 0]
doll_time = [-1, -1]
last_stop_time = 0.0
delayed_stop_flag = False
delayed_stop_time = 0

yolo_flag = True
line_flag = True
doll_all_flag = True

speed = 0
EN = 0


def line_preprocess(origin_img):
    # opencv读取就是BGR  转HSV
    hsv = cv2.cvtColor(origin_img, cv2.COLOR_BGR2HSV)
    # h = hsv[:,:,0]
    # s = hsv[:,:,1]
    # v = hsv[:,:,2]
    # ev = cv2.equalizeHist(v)
    # new_hsv = np.stack((h,s,ev),axis=2)
    # 把背景滤掉，里面的数字是需要留下的颜色的HSV的色域，需要自己找出来
    lower_color = np.array([H_min, S_min, V_min])
    higher_color = np.array([H_max, S_max, V_max])
    # 滤去背景留下车道，二值化，把大于大的小于小的滤去
    binary_img = cv2.inRange(hsv, lower_color, higher_color)
    # # 高斯模糊滤波
    # gs_img = cv2.GaussianBlur(binary_img, (5, 5), 0)
    # 创建腐蚀膨胀核，3*3矩形对二值化图像进行先膨胀再腐蚀
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # 腐蚀
    erode_img = cv2.erode(binary_img, kernel, iterations=1)
    # if change_flag_4 == False and change_flag_5 :
    #     erode_img = add_red_line(erode_img)
    # 膨胀
    dilate_img = cv2.dilate(erode_img, kernel, iterations=2)

    # 获取边界
    # line_img=cv2.Canny(erode_img)

    cv2.imshow("frame", dilate_img)
    # 返回获取的车道图像
    return dilate_img


def line_preprocess_2(origin_img):
    # opencv读取就是BGR  转HSV
    hsv = cv2.cvtColor(origin_img, cv2.COLOR_BGR2HSV)
    # h = hsv[:,:,0]
    # s = hsv[:,:,1]
    # v = hsv[:,:,2]
    # ev = cv2.equalizeHist(v)
    # new_hsv = np.stack((h,s,ev),axis=2)
    # 把背景滤掉，里面的数字是需要留下的颜色的HSV的色域，需要自己找出来
    lower_color = np.array([H_min_2, S_min_2, V_min_2])
    higher_color = np.array([H_max_2, S_max_2, V_max_2])
    # 滤去背景留下车道，二值化，把大于大的小于小的滤去
    binary_img = cv2.inRange(hsv, lower_color, higher_color)
    # # 高斯模糊滤波
    # gs_img = cv2.GaussianBlur(binary_img, (5, 5), 0)
    # 创建腐蚀膨胀核，3*3矩形对二值化图像进行先膨胀再腐蚀
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # 腐蚀
    erode_img = cv2.erode(binary_img, kernel, iterations=1)
    # 膨胀
    dilate_img = cv2.dilate(erode_img, kernel, iterations=2)

    # 获取边界
    # line_img=cv2.Canny(erode_img)

    # cv2.imshow("frame_2",dilate_img)
    # 返回获取的车道图像
    return dilate_img


# 这个函数区别于line_preprocess 这个是专门处理赛道中其他需要识别的颜色要素
# 如 坡道红线，人行道白线，红绿灯等
# 第二个参数传入待识别的要素 如 'red_line'
#  返回要素面积大小用于判断
def element_preprocess(img, element):
    blur_frame = cv2.medianBlur(img, 7)
    hsv_image = cv2.cvtColor(blur_frame, cv2.COLOR_BGR2HSV)
    # cv2.imshow("rgb_image",rgb_image)

    # 滤去背景留下车道，二值化，把大于大的小于小的滤去
    binary_img = cv2.inRange(hsv_image, HSV_Threshold[element]['L'], HSV_Threshold[element]['H'])
    # binary_img = cv2.inRange(rgb_image, np.array([R_min, G_min,B_min ]), np.array([  R_max,G_max,B_max]))
    # cv2.imshow("binary_img", binary_img)

    # 创建膨胀腐蚀核并进行膨胀腐蚀
    # erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    # dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    erode_kernel = (3, 3)
    dilate_kernel = (7, 7)
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    erode_img = cv2.erode(binary_img, erode_kernel)
    # cv2.imshow("erode_img", erode_img)
    dilate_img = cv2.dilate(erode_img, dilate_kernel)
    # if element != 'green' and element != 'red':
    #     mask = np.zeros_like(dilate_img)
    #     cv2.fillPoly(mask, mask_roi, 255)

    #     dilate_img  = cv2.bitwise_and(dilate_img ,mask)
    # cv2.imshow(element+'_img', dilate_img)

    # 查找轮廓
    contours, h = cv2.findContours(dilate_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    len_cont = len(contours)

    element_area = 0
    if len_cont > 0:
        c = max(contours, key=cv2.contourArea)
        contours_img = cv2.drawContours(img, c, -1, (0, 255, 0), 3)
        element_area = cv2.contourArea(c)
        # cv2.imshow("img", img)
        # for contour in contours:
        #     contours_img = cv2.drawContours(img, contour, -1, (0, 255, 0), 3)
        #     element_area += cv2.contourArea(contour)
        cv2.imshow("yolo", contours_img)
    # if element == "yellow":
    #     if element_area < 500:
    #         element_area = 0
    # print(element,"_area : ", element_area)
    return element_area


def cone_detect(img, element):
    blur_frame = cv2.medianBlur(img, 7)
    hsv_image = cv2.cvtColor(blur_frame, cv2.COLOR_BGR2HSV)
    binary_img = cv2.inRange(hsv_image, HSV_Threshold[element]['L'], HSV_Threshold[element]['H'])
    erode_kernel = (3, 3)
    dilate_kernel = (7, 7)
    # kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    erode_img = cv2.erode(binary_img, erode_kernel)
    # cv2.imshow("erode_img", erode_img)
    dilate_img = cv2.dilate(erode_img, dilate_kernel)
    contours, h = cv2.findContours(dilate_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    len_cont = len(contours)
    element_area = 0
    if len_cont > 0:
        c = max(contours, key=cv2.contourArea)
        # contours_img = cv2.drawContours(img, c, -1, (0, 255, 0), 3)
        obstacle_object = cv2.boundingRect(contours[0])
        element_area = cv2.contourArea(c)
        if element_area > 300:  # 对返回轮廓的高度进行筛选
            imgrectangle = cv2.rectangle(img, (obstacle_object[0], obstacle_object[1]),
                                         (obstacle_object[0] + obstacle_object[2],
                                          obstacle_object[1] + obstacle_object[3]), (0, 255, 0), 3)
            cv2.imshow('imgrectangle', imgrectangle)
            return element_area
    return 0


def add_left_line(binary_img):
    """在二值图像中添加从左下角开始从左往右、从下往上找到的第一个白色像素到右下角的白色直线"""
    height, width = binary_img.shape[:2]
    # 从左往右、从下往上查找第一个白色像素
    first_white = None
    for x in range(width):  # 从左到右遍历每一列
        for y in range(height - 1, -1, -1):  # 从下往上遍历每一行
            if binary_img[y, x] == 255:
                first_white = (x, y)
                break  # 找到当前列的第一个白点后跳出内层循环
        if first_white is not None:
            break  # 找到第一个白点后跳出外层循环

    # 如果找到白色像素，则绘制直线到右下角
    if first_white is not None:
        bottom_left = (0, height - 30)  # 右下角坐标
        cv2.line(binary_img, first_white, bottom_left, 255, 2)  # 255=白色，2=线宽

    return binary_img


def add_right_line(binary_img):
    """在二值图像中添加从右下角开始搜索到的第一个白色像素到右下角的白色直线"""
    height, width = binary_img.shape[:2]

    # 从右下角开始查找第一个白色像素（从右向左、从下向上）
    first_white = None
    for y in range(height - 1, -1, -1):  # 从下向上遍历每一行
        for x in range(width - 1, -1, -1):  # 从右向左遍历每一列
            if binary_img[y, x] == 255:
                first_white = (x, y)
                break
        if first_white is not None:
            break

    # 如果找到白色像素，则绘制直线到右下角
    if first_white is not None:
        bottom_right = (width - 1, height - 1)  # 右下角坐标
        cv2.line(binary_img, first_white, bottom_right, 255, 2)  # 255=白色，2=线宽

    return binary_img


def add_diagonal_line(binary_img):
    """在二值图像中添加从左下角开始从左往右、从下往上找到的第一个白色像素到右下角的白色直线"""
    height, width = binary_img.shape[:2]

    # 从左往右、从下往上查找第一个白色像素
    first_white = None
    for x in range(width):  # 从左到右遍历每一列
        for y in range(height - 1, -1, -1):  # 从下往上遍历每一行
            if binary_img[y, x] == 255:
                first_white = (x, y)
                break  # 找到当前列的第一个白点后跳出内层循环
        if first_white is not None:
            break  # 找到第一个白点后跳出外层循环

    # 如果找到白色像素，则绘制直线到右下角
    if first_white is not None:
        bottom_right = (width - 1, height - 1)  # 右下角坐标
        cv2.line(binary_img, first_white, bottom_right, 255, 2)  # 255=白色，2=线宽

    return binary_img


def add_change_line(binary_img):
    """在二值图像中添加从左下角开始从左往右、从下往上找到的第一个白色像素到右下角的白色直线"""
    height, width = binary_img.shape[:2]

    # 从左往右、从下往上查找第一个白色像素
    first_white = None
    for x in range(width):  # 从左到右遍历每一列
        for y in range(height - 1, -1, -1):  # 从下往上遍历每一行
            if binary_img[y, x] == 255:
                first_white = (x, y)
                break  # 找到当前列的第一个白点后跳出内层循环
        if first_white is not None:
            break  # 找到第一个白点后跳出外层循环

    # 如果找到白色像素，则绘制直线到右下角
    if first_white is not None:
        bottom_right = (width - 1, height - 20)  # 右下角坐标
        cv2.line(binary_img, first_white, bottom_right, 255, 2)  # 255=白色，2=线宽

    return binary_img


def add_red_line(binary_img):
    """在二值图像中添加从左下角开始从左往右、从下往上找到的第一个白色像素到右下角的白色直线"""
    height, width = binary_img.shape[:2]

    # 从左往右、从下往上查找第一个白色像素
    first_white = None
    for x in range(width):  # 从左到右遍历每一列
        for y in range(height - 1, -1, -1):  # 从下往上遍历每一行
            if binary_img[y, x] == 255:
                first_white = (x, y)
                break  # 找到当前列的第一个白点后跳出内层循环
        if first_white is not None:
            break  # 找到第一个白点后跳出外层循环

    # 如果找到白色像素，则绘制直线到右下角
    if first_white is not None:
        bottom_right = (width - 1, height - 20)  # 右下角坐标
        cv2.line(binary_img, first_white, bottom_right, 255, 2)  # 255=白色，2=线宽

    return binary_img


def HoughLines(line_roi):
    lines = cv2.HoughLinesP(line_roi, rho, theta, threshold, minLineLength=min_line_lenght, maxLineGap=max_line_gap)
    left_results, right_results, left_fit, right_fit = [], [], [], []

    # if change_flag_4 == False and change_flag_5:
    #     right_results = [(140,0),(240,40)]
    #     right_fit = np.poly1d([2.5,140])
    #     left_results = []
    #     left_fit = []
    # if danger_flag_3 == False and danger_flag_4 ==False:
    #     left_results = [(100,0),(30,70)]
    #     left_fit = np.poly1d([-1,100])
    #     right_results = []
    #     right_fit = []
    # elif danger_flag == False :
    #     first_white = add_diagonal_line(line_roi)
    #     right_results = [first_white,(240,70)]

    if lines is not None:
        left_lines, right_lines = [], []
        # drawing = np.zeros(
        #     (line_img.shape[0], line_img.shape[1], 3), dtype=np.uint8)
        for line in lines:
            for x1, y1, x2, y2 in line:
                if y1 != y2:
                    k = float(x1 - x2) / (y1 - y2)
                    if slope_max > abs(k) > slope_min:
                        if k > 0:
                            if (k > 0.2 and clean_right_flag == False) or (
                                    k > 0.2 and change_flag == False and change_flag_2 == False):  # 限速时去掉右线 变道时去掉右线，变道结束恢复
                                continue
                            if (x1 > x2 and x1 < 120) or (x2 > x1 and x2 < 120):
                                continue
                            right_lines.append(line)
                            # right_lines.pop(line)
                        elif k < 0:
                            if k > -1.4 and change_flag == False and change_flag_2 == False:  # 变道时筛选左线，变道结束恢复
                                continue
                            if (x1 > x2 and x2 > 120) or (x2 > x1 and x1 > 120):
                                continue
                            # midpoint_x = (x1 + x2) / 2
                            # distance_to_center = abs(midpoint_x - 120)  # 假设center_x是中心线的x坐标
                            # if distance_to_center > 80 and -1.6 < k < -0.9 :
                            #     continue
                            left_lines.append(line)
                    else:
                        continue

        if len(right_lines) > 0:
            clean_lines(right_lines, 0.1)
            right_points = [(x1, y1) for line in right_lines for x1, y1, x2, y2 in line]
            right_points = right_points + [(x2, y2) for line in right_lines for x1, y1, x2, y2 in line]
            ymax, ymin = find_points(right_lines)
            right_results, right_fit = least_squares_fit(right_points, ymin, ymax)

        if len(left_lines) > 0:
            clean_lines(left_lines, 0.1)
            left_points = [(x1, y1) for line in left_lines for x1, y1, x2, y2 in line]
            left_points = left_points + [(x2, y2) for line in left_lines for x1, y1, x2, y2 in line]
            ymax, ymin = find_points(left_lines)
            left_results, left_fit = least_squares_fit(left_points, ymin, ymax)
            # if danger_flag_3 == False and danger_flag_4:
            #     left_results = [(100,0),(30,70)]
            #     left_fit = np.poly1d([-1,100])
            #     right_results = []
            #     right_fit = []

        # if danger_flag == False :
        #     if len(left_lines) > 0 and len(right_lines) > 0:
        #         right_results[0] = left_results[1]
        #         right_results[1] = (240,70)
    return left_results, right_results, left_fit, right_fit


def least_squares_fit(point_list, ymin, ymax):
    # 最小二乘法拟合
    x = [p[0] for p in point_list]
    y = [p[1] for p in point_list]
    # polyfit第三个参数为拟合多项式的阶数，所以1代表线性
    # 这是反过来输入的所以竖直时K=0
    fit = np.polyfit(y, x, 1)
    fit_fn = np.poly1d(fit)  # 获取拟合的结果
    xmin = int(fit_fn(ymin))
    xmax = int(fit_fn(ymax))
    return [(xmin, ymin), (xmax, ymax)], fit


def find_points(lines):
    line_y_max = 0
    line_y_min = 999
    for line in lines:
        for x1, y1, x2, y2 in line:
            if y1 > line_y_max:
                line_y_max = y1
            if y2 > line_y_max:
                line_y_max = y2
            if y1 < line_y_min:
                line_y_min = y1
            if y2 < line_y_min:
                line_y_min = y2
    return line_y_max, line_y_min


def how_to_turn(shape, left_results, right_results, left_fit, right_fit):
    height = shape[0]
    width = shape[1]
    middle_line = width / 2
    # [(xmin, ymin), (xmax, ymax)]
    global road_width
    global start_cnt
    # error>0  右转
    # 两条线
    if len(left_results) > 0 and len(right_results) > 0:
        if start_cnt < 5 and EN == 1:
            start_cnt += 1
            road_width += (right_results[1][0] + right_results[0][0]) / 2 - (
                    left_results[1][0] + left_results[0][0]) / 2
            if start_cnt == 5:
                road_width /= 5
        # X = (left_results[1][0] + right_results[1][0]) / 2s

        X = (left_fit[0] * height / 2 + left_fit[1] + right_fit[0] * height / 2 + right_fit[1]) / 2
        # if change_flag_3 == False and change_flag_4:
        #    X = (left_fit[0] * height / 2 + left_fit[1])*0.4 + (right_fit[0] * height / 2 + right_fit[1]) *0.6

        if abs(left_results[1][1] - right_results[1][1]) < 20:
            X1 = (left_results[1][0] + right_results[1][0]) / 2
            X = (X + X1) / 2
        middle_line = X
        rho = -(middle_line - width / 2)
        # if clean_flag == False and green_light_flag:
        #     rho +=30
        # if green_light_flag == False:
        #     rho -=10

    # 只有右线-----左转
    elif len(left_results) == 0 and len(right_results) > 0:
        if start_cnt != 5:
            if turn_flag == False and side_walk_flag:
                road_width = 160
            else:
                road_width = 135
        X_top = right_results[0][0]
        X_bottom = (height - right_results[0][1]) * (right_results[0][0] - right_results[1][0]) / (
                right_results[0][1] - right_results[1][1]) + right_results[0][0]
        # X = (X_top - 10) / 2 + (X_bottom - width) / 2
        X = (X_top + X_bottom) / 2
        middle_line = X - road_width / 2
        # if change_flag_3 == False and change_flag_4:
        #    middle_line = X - road_width *0.57
        # 弯道
        # if right_fit[0] >= 1.3:
        # rho  = width/2-middle_line
        # 直道丢线
        # else:
        rho = width / 2 - middle_line
        rho = abs(rho)
        if  change_flag_4 == False and change_flag_5:
            rho = 48
        # if danger_flag == False:
        #     rho = 40

    # 只有左线-----右转
    elif len(right_results) == 0 and len(left_results) > 0:
        if start_cnt != 5:
            if turn_flag == False and side_walk_flag:
                road_width = 160
            else:
                road_width = 135
        X_top = left_results[0][0]
        X_bottom = (height - left_results[0][1]) * (left_results[0][0] - left_results[1][0]) / (
                left_results[0][1] - left_results[1][1]) + left_results[0][0]
        # X = (X_top + 10) / 2 + (X_bottom + width) / 2
        X = (X_top + X_bottom) / 2
        middle_line = X + road_width / 2
        # 弯道
        # if left_fit[0] <= -1.3:
        # rho = -middle_line
        # 直道丢线
        # else:
        rho = width / 2 - middle_line
        # if clean_flag == False and green_light_flag:
        #     rho +=15
        rho = abs(rho)
        rho = -rho


    else:
        rho = 0
        # print("11111")
        if turn_left_flag == False and turn_flag:
            # time.sleep(0.04)
            rho = 90
        elif turn_right_flag == False and turn_flag:
            rho = -89
    if traffic_flag == False and change_flag:  
        rho = rho*0.001
    # if  change_add_flag == False and change_flag_3 and 0<=rho<5:
    #     rho = 0
    #if change_flag_4 == False and change_flag_5:
       # rho = 45
    # if change_flag_4 == False and change_flag_5:
    #     rho = 0
    if danger_flag == False and danger_flag_2  :
        rho = 70
    if danger_flag_2 == False and danger_flag_3 :
        rho = 0
  
    print("middle_line: ", middle_line)
    # cv2.line(line_roi, (middle_line,105),(middle_line,0), (0, 255, 255), 5)
    if start_cnt == 5:
        print("road_width: ", road_width)
    return rho


def clean_lines(lines, threshold):
    # 迭代计算斜率均值，排除掉与差值差异较大的数据
    slope = [(y2 - y1) / (x2 - x1)
             for line in lines for x1, y1, x2, y2 in line]
    while len(lines) > 0:
        # 斜率平均值
        mean = np.mean(slope)
        diff = [abs(s - mean) for s in slope]
        idx = np.argmax(diff)
        if diff[idx] > threshold:
            slope.pop(idx)
            lines.pop(idx)
        else:
            break


def draw_lines(line_img, left_results, right_results, left_k, right_k):
    #if len(left_results) != 0:
        #cv2.line(line_img, left_results[0], left_results[1], (0, 0, 255), 10)
        #cv2.putText(line_img, str("left_k:%.2f" % left_k[0]), (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    #if len(right_results) != 0:
        #cv2.line(line_img, right_results[0], right_results[1], (0, 255, 0), 10)
        #cv2.putText(line_img, str("right_k:%.2f" % right_k[0]), (120, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0),
                    #2)
    cv2.imshow("line_img", line_img)


def tuple_transform(left_results, right_results):
    A_x = left_results[1][0]
    A_y = left_results[1][1]
    B_x = left_results[0][0]
    B_y = left_results[0][1]
    C_x = right_results[0][0]
    C_y = right_results[0][1]
    D_x = right_results[1][0]
    D_y = right_results[1][1]

    offset = 20

    return (A_x + offset, A_y), (B_x + int(offset / 2), B_y), (C_x, C_y), (D_x, D_y)


def wait(seconds):
    start_time = time.time()
    while time.time() - start_time < seconds:
        pass


class Servo_PD():
    def __init__(self, servo_p, servo_d):
        self.Kp = servo_p
        self.Kd = servo_d
        self.error = 0
        self.last_error = 0
        self.target = 0
        self.output = 0
        self.output_limit = 3.8

    def calc_servo_pd(self, error, kp, kd):
        self.error = error
        self.Kp = kp
        self.Kd = kd
        self.output = self.Kp * self.error + self.Kd * (self.error - self.last_error)
        self.last_error = self.error
        if self.output > self.output_limit:
            self.output = self.output_limit
        elif self.output < - self.output_limit:
            self.output = - self.output_limit
        return self.output


def speed_control(cls_id, area):
    global side_walk_flag
    global side_time
    global speed_limit_flag
    global speed_flag
    global turn_left_flag
    global turn_right_flag
    global stop_time
    global change_time
    global change_flag
    # global change_add_flag
    global change_flag_2
    global change_flag_3
    global change_flag_4
    global change_flag_5
    global turn_flag
    global turn_flag_2
    global turn_flag_3
    global red_light_flag
    global red_light_area
    global green_light_flag
    global green_light_area
    global danger_flag
    global danger_flag_2
    global danger_flag_3
    global danger_flag_4
    global danger_time
    global speed_4_flag
    global yolo_flag
    global traffic_flag
    global traffic_flag_2
    global cone_flag
    global speed
    global clean_right_flag
    global clean_flag_2
    global clean_time
    global clean_flag
    global delayed_stop_flag
    global delayed_stop_time
    global doll_all_flag
    global doll_time
    global audio_played
    # speed = speed_x

    if turn_left_flag and turn_right_flag and int(cls_id) == 4 and area > 700:  # 左转650
        turn_left_flag = False
        turn_time[0] = time.time()
    elif turn_right_flag and turn_left_flag and int(cls_id) == 5 and area > 700:  # 右转685
        turn_right_flag = False
        turn_time[0] = time.time()
    elif side_walk_flag and int(cls_id) == 1 and turn_flag == False and area >= 900:  # 转弯后人行道
        side_walk_flag = False
        # yolo_flag = False
        stop_time[0] = time.time()
        side_time[0] = time.time()
    elif speed_limit_flag and int(cls_id) == 3 and side_walk_flag == False and area > 900:  # 限速
        speed_limit_flag = False
        clean_right_flag = False  # 清除右边线
        speed_4_flag = True
        clean_flag = False
        # yolo_flag = False
        clean_time[0] = time.time()

    elif speed_flag and int(cls_id) == 2 and speed_limit_flag == False and area > 1000:  # 解除限速
        speed_flag = False
        # clean_right_flag = True
        yolo_flag = False

    elif traffic_flag and speed_flag == False:  # 限速结束，立马开启红绿灯状态
        traffic_flag_2 = False
        if speed_flag == False and red_light_flag and (
                red_light_area > green_light_area + 100 and red_light_area > 400):  # 用红色面积判断450
            red_light_flag = False
            delayed_stop_time = time.time() + 0.5
            traffic_time[0] = time.time()
        elif red_light_flag == False and green_light_flag and (
                green_light_area > red_light_area + 100 and green_light_area > 400):  # 绿色面积判断
            green_light_flag = False
            # delayed_stop_flag = False
            traffic_flag = False
            yolo_flag = True
        elif traffic_time[1] - traffic_time[0] > 5:  # 超过一定时间直接走，避免车不动
            traffic_flag = False
            # delayed_stop_flag = False
            yolo_flag = True

    elif traffic_flag == False and change_flag and int(cls_id) == 6 and area > 600:  # 变道500
        change_flag = False
        change_time[0] = time.time()

    elif change_flag == False and danger_flag and int(cls_id) == 0 and area > 360:  # 1130
        danger_flag = False
        cone_flag = False
        # yolo_flag = False
        danger_time[0] = time.time()
    if stop_time[0] != -1:
        speed = 0.0
        stop_time[1] = time.time()
    if stop_time[0] == -1 or stop_time[1] - stop_time[0] > 2:  # 控制停车时间
        if speed_4_flag:  # 限速
            speed = 0.25
            if speed_flag == False:
                speed_4_flag = False
        elif (turn_left_flag == True and turn_right_flag == True) and turn_flag:  # 起始速度
            speed = 0.3
        elif turn_flag:  # 转弯到转弯结束速度
            speed = 0.3
        elif turn_flag_2 == False and side_walk_flag:  # 转弯结束到人行道
            speed = 0.33
        elif turn_flag == False and turn_flag_2 and side_walk_flag:  # 转弯
            speed = 0.4
        elif side_walk_flag == False and speed_limit_flag:  # 人行道至限速
            speed = 0.45
        elif speed_flag == False and red_light_flag:  # 解除限速至红绿灯
            speed = 0.3
        elif traffic_flag and red_light_flag == False and green_light_flag and time.time() >= delayed_stop_time:  # 红绿灯停车
            # time.sleep(0.25)
            # wait(0.25)
            # speed = 0.0
            speed = 0.0
            traffic_time[1] = time.time()
        elif traffic_flag == False and change_flag:  # 停车结束至变道之前，降速识别标志牌
            speed = 0.15
        elif change_flag == False and change_flag_5:
            speed = 0.33
        elif change_flag_5 == False and danger_flag:
            speed = 0.3
        elif danger_flag == False:
            speed = 0.32

        else:
            speed = speed_x
        # elif green_light_flag == False :
        #     speed = 0.25

        stop_time = [-1, -1]

        if turn_time[0] != 0 and (turn_left_flag == False or turn_right_flag == False):  # 控制转向时间
            turn_time[1] = time.time()
            if turn_time[1] - turn_time[0] > 1.2:
                turn_flag = False
            if turn_time[1] - turn_time[0] > 5.0:
                turn_flag_2 = False
            if turn_time[1] - turn_time[0] > 5.2:
                turn_flag_3 = False
        if change_time[0] != 0 and change_flag == False:  # 控制变道时间
            change_time[1] = time.time()
            if change_time[1] - change_time[0] > 2.1:
                change_flag_2 = True
                # if change_time[1] - change_time[0] > 2.85:
                #     change_add_flag = False
            # if change_time[1] - change_time[0] > 3.5:
            #     change_flag_3 = False
            if change_time[1] - change_time[0] > 3.8:  # 5/4.5
                change_flag_4 = False
            if change_time[1] - change_time[0] > 4.7:
                change_flag_5 = False
                # if change_time[1] - change_time[0] > 5.6:#5.3
                #     change_flag_5 = False
        if danger_time[0] != 0 and danger_flag == False:
            danger_time[1] = time.time()
            if danger_time[1] - danger_time[0] > 0.52:  # 0.54
                danger_flag_2 = False
                if danger_time[1] - danger_time[0] > 0.8:  # 2.3weixianqianwandao
                    danger_flag_3 = False
                    if not audio_played:
                        audio_played = True
                        playsound('/home/jetson/Desktop/worning.mp3')
                       
                    #playsound('/home/jetson/Desktop/worning.mp3')
                # if danger_time[1] - danger_time[0] > 2.2:

        if clean_time[0] != 0 and clean_flag == False:
            clean_time[1] = time.time()
            if clean_time[1] - clean_time[0] > 4:
                clean_right_flag = True
                if clean_time[1] - clean_time[0] > 6:
                    # yolo_flag = True
                    clean_flag_2 = False
                    clean_time = [0, 0]
        if side_time[0] != 0 and side_walk_flag == False:
            side_time[1] = time.time()
            if side_time[1] - side_time[0] > 6:
                # yolo_flag = True
                side_time = [0, 0]

    print("speed: ", speed)
    return speed


def switch_callback(msg):
    global EN
    EN = msg.data


if __name__ == "__main__":
    rospy.init_node("opencv_new_main")
    pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
    twist = Twist()
    PLUGIN_LIBRARY = "/home/jetson/Desktop/ai_control-FULL-3.0/src/opencv_detection/scripts/2025/libmyplugins.so"
    engine_file_path = "/home/jetson/Desktop/ai_control-FULL-3.0/src/opencv_detection/scripts/2025/best.engine"
    categories = ["danger", "side_walk", "speed", "speed_limit", "turn_left", "turn_right", "lane_change", "red_light",
                  "green_light", "doll_all"]

    # yolo_flag = True
    # line_flag = True

    # Servo_Kp = 0.022
    # Servo_Kd = 0.062
    # Servo_Kp = 0.016
    # Servo_Kd = 0.056
    # Servo_Kp = 0.014
    # Servo_Turn_Kp = 0.02
    # Servo_Kd = 0.055

    speed_x = 0.35

    Servo_Kp = 0.013
    Servo_Turn_Kp = 0.017
    Servo_Kd = 0.065  # 0.057
    # if change_flag == False and change_flag_3 == False :
    #     Servo_Kp = 0.021
    #     Servo_Turn_Kp = 0.041
    #     Servo_Kd = 0.088 #0.057

    start_time = 0
    end_time = 0

    redline_flag = 0
    crossing_flag = 0
    yellow_flag = 0

    redline_area = 0
    crossing_area = 0
    yellow_area = 0

    cap = cv2.VideoCapture(0,cv2.CAP_V4L2)
    Servo = Servo_PD(Servo_Kp, Servo_Kd)
    ctypes.CDLL(PLUGIN_LIBRARY)
    yolov5_wrapper = YoLov5TRT(engine_file_path)
    rospy.loginfo("enter opencv_main")
    while not rospy.is_shutdown():
        ret, img = cap.read()
        if not ret:
            continue
        # print(img.shape)
        img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        end_time = start_time
        start_time = time.time()
        fps = 1 / (start_time - end_time)
        # print("EN " ,EN)

        if clean_right_flag == False:
            mask_points = np.array([[(0, 70), (118, 0), (240, 0), (240, 70)]])
        elif turn_flag == False and side_walk_flag:
            if turn_left_flag == False and turn_flag_2 == False:
                mask_points = np.array([[(0, 70), (0, 0), (130, 0), (130, 70)]])
            elif turn_right_flag == False and turn_flag_2 == False:
                mask_points = np.array([[(110, 70), (110, 0), (240, 0), (240, 70)]])
            elif turn_left_flag == False and turn_flag_2:
                mask_points = np.array([[(0, 70), (0, 60), (120, 0), (240, 0), (240, 70)]])
            elif turn_right_flag == False and turn_flag_2:
                mask_points = np.array([[(0, 70), (0, 0), (120, 0), (240, 60), (240, 70)]])
        elif change_flag == False and change_flag_2 == False:
            mask_points = np.array([[(0, 70), (90, 0), (240, 0), (240, 70)]])
        #elif change_flag_4 == False and change_flag_5:
            #mask_points = np.array([[(90, 70), (90, 0), (240, 0), (240, 70)]])
        else:
            mask_points = np.array([[(0, 70), (0, 50), (50, 0), (190, 0), (240, 50), (240, 70)]])
        mask = np.zeros((70, 240), dtype=np.uint8)
        cv2.fillPoly(mask, mask_points, 255)
        if line_flag:
            # element_img = img[135:240 , 25:285, : ]
            line_img = cv2.resize(img, (240, 180), interpolation=cv2.INTER_AREA)
            if change_flag == False and change_flag_5:
                #     line_img = line_img[110:180, :, :]
                min_line_lenght = 70
                max_line_gap = 30
            elif turn_flag:
                min_line_lenght = 12

            elif danger_flag == False and danger_flag_3:
                min_line_lenght = 110
            else:
                min_line_lenght = 30
                max_line_gap = 20

            line_img = line_img[90:160, :, :]  # h*w
            # line_img_2 = line_img.copy()
            line_roi = line_preprocess(line_img)

            if change_flag == False:  # 变道状态时右边线红色处理
                line_roi_2 = line_preprocess_2(line_img)
                # if change_flag_4 == False and change_flag_5:
                #     line_roi_2 = add_change_line(line_roi_2)
                line_roi = cv2.bitwise_or(line_roi, line_roi_2)  # 右边线与左边线合并
            if (turn_flag_2 == False and side_walk_flag) or change_flag == False:
                slope_max = 5.0
            else:
                slope_max = 3.0
            line_roi = cv2.bitwise_and(line_roi, mask)
            if turn_flag_2 == False and turn_flag_3:
                if turn_right_flag == False:
                    line_roi = add_left_line(line_roi)
                elif turn_left_flag == False:
                    line_roi = add_right_line(line_roi)
            #elif danger_flag == False and danger_flag_2:
            #    line_roi = add_diagonal_line(line_roi)
            line_shape = line_img.shape
            cv2.imshow("frame", line_roi)
            left_results, right_results, left_fit, right_fit = HoughLines(line_roi)
            error = how_to_turn(line_shape, left_results, right_results, left_fit, right_fit)
            if speed == 0.0:
                error = 0
            # if speed_flag == False and traffic_flag :
            #     if error <= -50 :
            #         error = -50
            print("error:", error)
            if change_flag == False and change_flag_2 == False:
                Servo_Kp = 0.014
                Servo_Turn_Kp = 0.021
                Kd = 0.065  # 0.057
            else:
                Servo_Kp = 0.014
                Servo_Turn_Kp = 0.017
                Kd = 0.065  # 0.057
            if abs(error) > 60:
                Kp = Servo_Turn_Kp
            elif 60 >= abs(error) > 30:
                Kp = (Servo_Turn_Kp + Servo_Kp) * 0.5
            else:
                Kp = Servo_Kp
            # if speed_x > 0.88 and speed == 0.7:
            #     Kp = 0.013
            output = Servo.calc_servo_pd(error, Kp, Kd)
            # cv2.imshow("mask",mask)
            # if turn_flag == False:
            draw_lines(line_img, left_results, right_results, left_fit, right_fit)

        cls_id = 5
        area = 0

        if yolo_flag:
            frame = img[:180, :320, :]
            frame = cv2.resize(frame, (192, 144), cv2.INTER_AREA)
            result_boxes, result_scores, result_classid, use_time = yolov5_wrapper.infer(frame)
            if len(result_classid) != 0:
                cls_id, area, max_box, score = get_max_area(result_boxes, result_classid, result_scores)
                if clean_flag_2 == False and int(cls_id) == 3:
                    cls_id = 2
                if area > 100 and score >= 0.8:
                    draw_rerectangle(frame, max_box, categories[cls_id], score, area)
                    # cv2.imshow("yolo", frame)
            cv2.imshow("yolo", frame)

        if traffic_flag and traffic_flag_2 == False:
            element_img = img[:180, :320, :]
            element_img = cv2.resize(element_img, (192, 144), cv2.INTER_AREA)
            green_img = element_img.copy()
            red_light_area = element_preprocess(element_img, 'red')
            if clean_flag_2 == False and green_light_flag:
                green_light_area = element_preprocess(green_img, 'green')
            print("green_light_area: ", green_light_area)
            print("red_light_area: ", red_light_area)

        if doll_all_flag and int(cls_id) == 9 and area > 700:
            twist.linear.x = 0
            twist.angular.z = 0
            doll_all_flag = False
            last_stop_time = time.time()
        elif (doll_all_flag == False and len(result_classid) == 0) or int(cls_id) != 9:
            if time.time() - last_stop_time > 3:
                doll_all_flag = True
        if doll_all_flag:
            twist.linear.x = speed_control(cls_id, area)
            twist.angular.z = output

        pub.publish(twist)

        print("fps: ",fps)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            pub.publish(twist)
            break

    rospy.loginfo("exit  opencv_main")
    yolov5_wrapper.destroy()
    cap.release()
    cv2.destroyAllWindows()
