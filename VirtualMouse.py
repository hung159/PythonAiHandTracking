import cv2
import time
import pyautogui
import numpy as np
import HandTrackingModule as htm


def is_fist(lm_list):
    if len(lm_list) == 0:
        return False
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    for tip_id, pip_id in zip(tip_ids, pip_ids):
        if lm_list[tip_id][2] < lm_list[pip_id][2]:
            return False
    return True


def get_wrist(lm_list):
    if len(lm_list) == 0:
        return None
    return lm_list[0][1], lm_list[0][2]


def main():
    wCam, hCam = 480, 270
    frameR = 80
    min_smooth = 2
    max_smooth = 10
    speed_factor = 1.6
    draw_landmarks = False

    pTime = 0
    plocX, plocY = 0, 0
    clocX, clocY = 0, 0
    click_down = False
    active_hand_idx = None
    active_wrist = None

    cap = cv2.VideoCapture(0)
    cap.set(3, wCam)
    cap.set(4, hCam)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))

    detector = htm.HandDetector(maxHands=2, detectionCon=0.7, trackCon=0.7, modelComplexity=0)
    wScr, hScr = pyautogui.size()
    pyautogui.FAILSAFE = False

    while True:
        success, img = cap.read()
        if not success:
            continue

        img = detector.findHands(img, draw=draw_landmarks)
        hand_count = 0
        if detector.results and detector.results.multi_hand_landmarks:
            hand_count = len(detector.results.multi_hand_landmarks)

        lmList_hand0 = detector.findPosition(img, handNo=0, draw=draw_landmarks) if hand_count >= 1 else []
        lmList_hand1 = detector.findPosition(img, handNo=1, draw=draw_landmarks) if hand_count >= 2 else []

        if hand_count == 0:
            active_hand_idx = None
            active_wrist = None
            click_down = False
        elif active_hand_idx is None:
            # Tay xuất hiện đầu tiên sẽ điều khiển chuột
            active_hand_idx = 0
            active_wrist = get_wrist(lmList_hand0)
        elif hand_count == 2 and active_wrist is not None:
            # Giữ đúng tay đang điều khiển khi thứ tự tay bị đảo
            wrist0 = get_wrist(lmList_hand0)
            wrist1 = get_wrist(lmList_hand1)
            if wrist0 and wrist1:
                d0 = np.hypot(wrist0[0] - active_wrist[0], wrist0[1] - active_wrist[1])
                d1 = np.hypot(wrist1[0] - active_wrist[0], wrist1[1] - active_wrist[1])
                active_hand_idx = 0 if d0 <= d1 else 1
                active_wrist = wrist0 if active_hand_idx == 0 else wrist1

        lmList_move = lmList_hand0 if active_hand_idx == 0 else lmList_hand1
        lmList_click = lmList_hand1 if active_hand_idx == 0 else lmList_hand0

        if len(lmList_move) != 0:
            x1, y1 = lmList_move[8][1], lmList_move[8][2]
            x2, y2 = lmList_move[6][1], lmList_move[6][2]

            # Vùng hoạt động để tránh rung ở mép khung hình
            cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR), (255, 0, 255), 2)

            # Kiểm tra ngón trỏ đang duỗi thẳng để di chuyển chuột
            if y1 < y2 - 5:
                x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
                y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))
                x3 = wScr - x3
                # Làm mượt thích ứng: tay đi nhanh thì mượt ít, tay đi chậm thì mượt nhiều
                dist = np.hypot(x3 - plocX, y3 - plocY)
                smooth = np.interp(dist, [0, 200], [max_smooth, min_smooth])
                clocX = plocX + (x3 - plocX) / smooth
                clocY = plocY + (y3 - plocY) / smooth
                # Tăng tốc theo delta để không bị văng chuột xuống mép
                moveX = plocX + (clocX - plocX) * speed_factor
                moveY = plocY + (clocY - plocY) * speed_factor
                moveX = np.clip(moveX, 0, wScr)
                moveY = np.clip(moveY, 0, hScr)
                pyautogui.moveTo(moveX, moveY)
                plocX, plocY = moveX, moveY

        if len(lmList_click) != 0:
            fist = is_fist(lmList_click)
            if fist and not click_down:
                pyautogui.click()
                click_down = True
            if not fist:
                click_down = False

        cTime = time.time()
        fps = 1 / (cTime - pTime) if cTime != pTime else 0
        pTime = cTime
        cv2.putText(img, f"FPS: {int(fps)}", (10, 40), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)

        cv2.imshow("Virtual Mouse", img)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

