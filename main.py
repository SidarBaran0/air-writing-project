import cv2
import numpy as np
import mediapipe as mp


# Kamera
cap = cv2.VideoCapture(0)

# MediaPipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Canvas (tegning lagres her)
canvas = None

# Forrige punkt (for å tegne linje)
prev_x, prev_y = 0, 0

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)

    if canvas is None:
        canvas = np.zeros_like(img)

    # Konverter til RGB
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand, mp_hands.HAND_CONNECTIONS)

            # Fingertupper
            landmarks = hand.landmark

            h, w, _ = img.shape

            index_finger = landmarks[8]
            middle_finger = landmarks[12]

            ix, iy = int(index_finger.x * w), int(index_finger.y * h)
            mx, my = int(middle_finger.x * w), int(middle_finger.y * h)

            # Hvis kun pekefinger er oppe → tegn
            if index_finger.y < landmarks[6].y and middle_finger.y > landmarks[10].y:
                cv2.circle(img, (ix, iy), 8, (0, 255, 0), cv2.FILLED)

                if prev_x == 0 and prev_y == 0:
                    prev_x, prev_y = ix, iy

                cv2.line(canvas, (prev_x, prev_y), (ix, iy), (0, 0, 255), 10)
                prev_x, prev_y = ix, iy

            # Hvis to fingre → viskelær / pause
            elif index_finger.y < landmarks[6].y and middle_finger.y < landmarks[10].y:
                cv2.circle(img, (ix, iy), 20, (0, 0, 255), cv2.FILLED)

                # VISK (tegn svart på canvas)
                cv2.circle(canvas, (ix, iy), 30, (0, 0, 0), cv2.FILLED)

                prev_x, prev_y = 0, 0
            # STOPP (ingen tegning)
            else:
                prev_x, prev_y = 0, 0

    # Kombiner kamera + tegning
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray_canvas, 50, 255, cv2.THRESH_BINARY_INV)
    inv = cv2.cvtColor(inv, cv2.COLOR_GRAY2BGR)

    img = cv2.bitwise_and(img, inv)
    img = cv2.bitwise_or(img, canvas)

    cv2.imshow("Air Drawing", img)

    key = cv2.waitKey(1)

    # Trykk 'c' for å clear
    if key == ord('c'):
        canvas = np.zeros_like(img)

    # ESC for å avslutte
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()