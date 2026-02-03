import cv2
import time
import mediapipe as mp
import numpy as np
import pyautogui


def clamp(value, min_v, max_v):
    return max(min_v, min(max_v, value))


def mean_point(landmarks, idxs, w, h):
    xs = [landmarks[i].x * w for i in idxs]
    ys = [landmarks[i].y * h for i in idxs]
    return float(np.mean(xs)), float(np.mean(ys))


def ratio_in_eye(landmarks, w, h, left_corner, right_corner, top_idx, bottom_idx, iris_idxs):
    left_x, left_y = landmarks[left_corner].x * w, landmarks[left_corner].y * h
    right_x, right_y = landmarks[right_corner].x * w, landmarks[right_corner].y * h
    top_y = landmarks[top_idx].y * h
    bottom_y = landmarks[bottom_idx].y * h
    iris_x, iris_y = mean_point(landmarks, iris_idxs, w, h)

    eye_w = max(1.0, right_x - left_x)
    eye_h = max(1.0, bottom_y - top_y)

    rx = (iris_x - left_x) / eye_w
    ry = (iris_y - top_y) / eye_h
    return rx, ry


def main():
    wCam, hCam = 640, 360
    smooth = 7
    draw_debug = True

    pyautogui.FAILSAFE = False
    wScr, hScr = pyautogui.size()

    cap = cv2.VideoCapture(0)
    cap.set(3, wCam)
    cap.set(4, hCam)

    mp_face = mp.solutions.face_mesh
    face_mesh = mp_face.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    pTime = 0
    plocX, plocY = wScr / 2, hScr / 2

    # Hiệu chuẩn: 4 góc màn hình theo thứ tự
    calib_points = ["top-left", "top-right", "bottom-right", "bottom-left"]
    calib_data = {}
    calib_idx = 0

    while True:
        success, img = cap.read()
        if not success:
            continue

        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0].landmark

            # Trái: 33-133, 159-145, iris 468-472
            # Phải: 362-263, 386-374, iris 473-477
            rx_l, ry_l = ratio_in_eye(face_landmarks, wCam, hCam, 33, 133, 159, 145, [468, 469, 470, 471, 472])
            rx_r, ry_r = ratio_in_eye(face_landmarks, wCam, hCam, 362, 263, 386, 374, [473, 474, 475, 476, 477])

            rx = (rx_l + rx_r) / 2.0
            ry = (ry_l + ry_r) / 2.0

            if len(calib_data) == 4:
                min_rx = min(calib_data["top-left"][0], calib_data["bottom-left"][0])
                max_rx = max(calib_data["top-right"][0], calib_data["bottom-right"][0])
                min_ry = min(calib_data["top-left"][1], calib_data["top-right"][1])
                max_ry = max(calib_data["bottom-left"][1], calib_data["bottom-right"][1])

                nx = (rx - min_rx) / max(1e-6, (max_rx - min_rx))
                ny = (ry - min_ry) / max(1e-6, (max_ry - min_ry))
                nx = clamp(nx, 0.0, 1.0)
                ny = clamp(ny, 0.0, 1.0)

                targetX = nx * wScr
                targetY = ny * hScr
            else:
                # Chưa hiệu chuẩn thì chỉ hiển thị để canh
                targetX = wScr / 2
                targetY = hScr / 2

            clocX = plocX + (targetX - plocX) / smooth
            clocY = plocY + (targetY - plocY) / smooth
            pyautogui.moveTo(clocX, clocY)
            plocX, plocY = clocX, clocY

            if draw_debug:
                for idx in [33, 133, 159, 145, 362, 263, 386, 374]:
                    x = int(face_landmarks[idx].x * wCam)
                    y = int(face_landmarks[idx].y * hCam)
                    cv2.circle(img, (x, y), 2, (0, 255, 0), cv2.FILLED)
                for idx in [468, 469, 470, 471, 472, 473, 474, 475, 476, 477]:
                    x = int(face_landmarks[idx].x * wCam)
                    y = int(face_landmarks[idx].y * hCam)
                    cv2.circle(img, (x, y), 1, (255, 0, 255), cv2.FILLED)

        cTime = time.time()
        fps = 1 / (cTime - pTime) if cTime != pTime else 0
        pTime = cTime

        cv2.putText(img, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
        if len(calib_data) < 4:
            msg = f"Nhan phim C de luu: {calib_points[calib_idx]}"
        else:
            msg = "Calib xong - an R de calib lai"
        cv2.putText(img, msg, (10, 60), cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 255), 2)

        cv2.imshow("Eye Mouse", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            calib_data = {}
            calib_idx = 0
        if key == ord("c") and results.multi_face_landmarks:
            if calib_idx < 4:
                calib_data[calib_points[calib_idx]] = (rx, ry)
                calib_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

