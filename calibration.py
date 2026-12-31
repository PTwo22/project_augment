import cv2
import numpy as np

CHECKERBOARD = (8,5)
SQUARE_SIZE_M = 0.0095 # 2.5cm
TARGET_SAMPLES = 18 # arbitrary

# prep 3d obj points - increments by SQUARE_SIZE_M
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0: CHECKERBOARD[0], 0: CHECKERBOARD[1]].T.reshape(-1,2)
objp *= SQUARE_SIZE_M

obj_points = [] #3d points in board image
img_points = [] #2d points in image plane

cap =cv2.VideoCapture(0)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

print("Press 'c' when corners are detected to capture a sample. Press 'q' to quit early.")

while len(obj_points) < TARGET_SAMPLES:
    success, frame = cap.read()
    if not success:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    display = frame.copy()
    if found:
        corners_refined = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria) # sub pixel criteria
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners_refined, found)

    cv2.putText(
        display, f"Samples: {len(obj_points)}/{TARGET_SAMPLES}", (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
    )
    cv2.imshow("Calibration", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("c") and found:
        obj_points.append(objp)
        img_points.append(corners_refined)
        print(f"Captured sample {len(obj_points)}/{TARGET_SAMPLES}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if len(obj_points) >= 10:
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, gray.shape[::-1], None, None
    )
    np.savez("calibration.npz", camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    print(f"Calibration complete! RMS reprojection error: {ret:.4f}") # root-mean-square pixel distance
    print("Saved to calibration.npz")
else:
    print("Not enough samples captured to calibrate.")
