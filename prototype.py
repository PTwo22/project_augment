import cv2
import cv2.aruco as aruco
import numpy as np
import os


def load_augmented_images(path):
    """
    looks at markers/ folder to extract all the image ids (to correlate with the aruco markers)
    """
    my_list = os.listdir(path)
    num_of_markers = len(my_list)
    print("total num of markers:", num_of_markers)

    aug_dicts = {}

    for img_path in my_list:
        key = int(os.path.splitext(img_path)[0]) # e.g. split 1.png to 1 and png
        img_aug = cv2.imread(f"{path}/{img_path}")
        aug_dicts[key] = img_aug

    return aug_dicts


def find_aruco_markers(img, marker_size=6, total_markers=250, draw=True):
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    key = getattr(aruco, f"DICT_{marker_size}X{marker_size}_{total_markers}")
    aruco_dict = aruco.getPredefinedDictionary(key)
    aruco_param = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(aruco_dict, aruco_param)

    bbox, ids, rejected = detector.detectMarkers(img_gray)

    # bbox, ids, rejected = aruco.detectMarkers(imgGray, arucoDict, parameters=arucoParam) # returns bounding boxes, ids, and rejected markers

    # print(ids)
    if draw:
        aruco.drawDetectedMarkers(img, bbox)

    return [bbox, ids]

def augment_aruco(bbox, id, img, img_aug, draw_id=True):

    tl = bbox[0][0][0], bbox[0][0][1]
    tr = bbox[0][1][0], bbox[0][1][1]
    br = bbox[0][2][0], bbox[0][2][1]
    bl = bbox[0][3][0], bbox[0][3][1]

    # corners = bbox[0]
    # tl = (int(corners[0][0]), int(corners[0][1]))
    # tr = (int(corners[1][0]), int(corners[1][1]))
    # br = (int(corners[2][0]), int(corners[2][1]))
    # bl = (int(corners[3][0]), int(corners[3][1]))
    
    height, width, channels = img_aug.shape

    pts1 = np.array([tl, tr, br, bl])
    # pts1 = np.float32([tl, tr, br, bl])
    pts2 = np.float32([[0,0], [width,0], [width,height], [0,height]])

    matrix, _ = cv2.findHomography(pts2, pts1)
    img_out = cv2.warpPerspective(img_aug, matrix, (img.shape[1], img.shape[0]))

    cv2.fillConvexPoly(img, pts1.astype(int), (0,0,0)) # make it black so we can combine with img_out

    img_out = img + img_out

    if draw_id:
        cv2.putText(img_out, str(id), (int(tl[0]), int(tl[1])), cv2.FONT_HERSHEY_PLAIN, 2, (255,0,255), 2)
        # label = str(int(np.asarray(id).flat[0]))
        # cv2.putText(img_out, label, tl, cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
        
    return img_out
    

def main():
    cap = cv2.VideoCapture(0)
    # img_aug = cv2.imread("images/test.png")
    aug_dict = load_augmented_images("markers")

    while True:
        success, img = cap.read()
        aruco_found = find_aruco_markers(img)

        # loop through all markers and augment each one
        if len(aruco_found[0]) != 0:
             for bbox, id in zip(aruco_found[0], aruco_found[1]):
                # print(bbox, id)
                if int(id) in aug_dict.keys(): # may replace with int(id[0])
                    img = augment_aruco(bbox, id, img, aug_dict[int(id)])

        cv2.imshow("Image", img)
        # cv2.waitKey(1)

        if cv2.waitKey(1) & 0xFF == ord("q"):
                break



if __name__ == "__main__":
    main()