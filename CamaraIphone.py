import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_MSMF)

if not cap.isOpened():
    print("No se pudo abrir la cámara")
else:
    time.sleep(2)

    while True:
        ret, frame = cap.read()

        if ret and frame is not None:
            print("Brillo:", frame.mean(), "Variación:", frame.std())
            cv2.imshow("iPhone - Camo", frame)
        else:
            print("No se recibió imagen")

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()