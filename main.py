import cv2
import cv2.aruco as aruco
import numpy as np
import os

def findArucoMarkers(img, markerSize=6, totalMarkers=250, draw=True):
    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    key = getattr(aruco, f"DICT_{markerSize}X{markerSize}_{totalMarkers}")
    arucoDict = aruco.getPredefinedDictionary(key)
    arucoParam = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(arucoDict, arucoParam)

    bbox, ids, rejected = detector.detectMarkers(imgGray)

    # bbox, ids, rejected = aruco.detectMarkers(imgGray, arucoDict, parameters=arucoParam) # returns bounding boxes, ids, and rejected markers

    print(ids)

def main():
    cap = cv2.VideoCapture(0)

    while True:
        success, img = cap.read()
        findArucoMarkers(img)
        cv2.imshow("Image", img)
        cv2.waitKey(1)

        if cv2.waitKey(1) & 0xFF == ord("q"):
                break



if __name__ == "__main__":
    main()