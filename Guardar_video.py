import cv2

# La cámara webcam es 0
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("No se pudo abrir la camara")

# Obtener resolución de la cámara
ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Configurar video de salida
fps = 30
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(
    "video_camara.mp4",
    fourcc,
    fps,
    (ancho, alto)
)

if not video.isOpened():
    raise RuntimeError("No se pudo crear el archivo de video")

print(f"Grabando video: {ancho}x{alto} a {fps} FPS")
print("Presiona Q para finalizar.")

while True:
    ok, frame = cap.read()

    if not ok:
        print("No se pudo recibir el fotograma")
        break

    # Guardar fotograma
    video.write(frame)

    # Mostrar cámara
    cv2.imshow("Camara - PlantaCuero", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Liberar recursos
cap.release()
video.release()
cv2.destroyAllWindows()

print("Video guardado como video_camara.mp4")