import cv2
from webcam import Webcam

WINDOW_1 = "emma-stone-window"
WINDOW_2 = "brad-pitt-window"
WINDOW_3 = "webcam-window"

wcam = Webcam(h=640)


trained_face_data = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")


emma_stone_img = cv2.imread("emma-stone.jpg")
assert emma_stone_img is not None
emma_stone_gray = cv2.cvtColor(emma_stone_img, cv2.COLOR_BGR2GRAY)
emma_coordi = trained_face_data.detectMultiScale(emma_stone_gray)
for x, y, w, h in emma_coordi:
    cv2.rectangle(emma_stone_img, (x, y), (x + w, y + h), (0, 255, 0), 5)


brad_pitt_img = cv2.imread("brad-pitt.png")
assert brad_pitt_img is not None
brad_pitt_gray = cv2.cvtColor(brad_pitt_img, cv2.COLOR_BGR2GRAY)
brad_coordi = trained_face_data.detectMultiScale(brad_pitt_gray)
for x, y, w, h in brad_coordi:
    cv2.rectangle(brad_pitt_img, (x, y), (x + w, y + h), (0, 255, 0), 5)


# creating the different windows
cv2.namedWindow(WINDOW_1)
cv2.namedWindow(WINDOW_2)
cv2.namedWindow(WINDOW_3)


cv2.imshow(WINDOW_1, emma_stone_img)
cv2.imshow(WINDOW_2, brad_pitt_img)
for frame in wcam:
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    coordinates = trained_face_data.detectMultiScale(gray_frame)
    for x, y, w, h in coordinates:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 5)
    cv2.imshow(WINDOW_3, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
