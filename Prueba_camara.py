import cv2

# La camara webcam es 0
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

while True:
    ok, frame = cap.read()

    if not ok:
        print("No se pudo recibir el fotograma")
        break

    cv2.imshow("Camara - PlantaCuero", frame)
    #print("Ancho:", cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #print("Alto:", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()