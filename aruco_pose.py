import cv2
import cv2.aruco as aruco
import numpy as np

MARKER_SIZE_M = 0.0115  # size on phone

calib = np.load("calibration.npz")
camera_matrix = calib["camera_matrix"]
dist_coeffs = calib["dist_coeffs"]

# 4 corners of the marker in marker-local 3D coordinates (Z = 0 plane)
half = MARKER_SIZE_M / 2.0
marker_3d_pts = np.array(
    [
        [-half, half, 0.0], # top-left
        [half, half, 0.0], # top-right
        [half, -half, 0.0], # bottom-right
        [-half, -half, 0.0], # bottom-left
    ],
    dtype=np.float32,
)

aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
detector = aruco.ArucoDetector(aruco_dict, aruco.DetectorParameters())

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners_list, ids, _ = detector.detectMarkers(gray)
    if ids is not None:
        aruco.drawDetectedMarkers(frame, corners_list, ids)

        for corners, marker_id in zip(corners_list, ids.flatten()):
            image_2d_pts = corners.reshape(4, 2).astype(np.float32)
            success, rvec, tvec = cv2.solvePnP( # docs: https://docs.opencv.org/4.13.0/d5/d1f/calib3d_solvePnP.html
                marker_3d_pts,
                image_2d_pts,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )

            if success:
                # draw 3D X (red), Y (green), Z (blue) axes of length MARKER_SIZE_M
                cv2.drawFrameAxes(
                    frame, camera_matrix, dist_coeffs, rvec, tvec, MARKER_SIZE_M
                )
                # tvec[2][0] is distance along the camera's Z axis in meters
                dist_m = float(np.linalg.norm(tvec))
                tl = tuple(image_2d_pts[0].astype(int))
                cv2.putText(
                    frame,
                    f"ID {int(marker_id)} | {dist_m:.2f}m",
                    (tl[0], max(20, tl[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                )

    cv2.imshow("ArUco 3D Pose", frame)
    if (cv2.waitKey(1) & 0xFF) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()