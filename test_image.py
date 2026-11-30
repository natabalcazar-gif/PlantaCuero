import os
import time
import shutil
import torch
import json
import cv2
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import plot_results

# ============================================================
# CONFIGURACIÓN
# ============================================================

#IMAGE_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/retazoscueros.jpg"
IMAGE_PATH = "C:/PlantaCuero/PlantaCuero/images/retazoscueros.jpg"
#CHECKPOINT_PATH = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3.pt"
CHECKPOINT_PATH = "C:/PlantaCuero/PlantaCuero/sam3.pt"

# ============================================================
# INFORMACIÓN DEL SISTEMA
# ============================================================

print("=" * 60)
print("SAM3 - PRUEBA CON RETAZOS DE CUERO")
print("=" * 60)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")
print(f"GPUs: {torch.cuda.device_count()}")

for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

# ============================================================
# CARGAR MODELO
# ============================================================

print("\nCargando SAM3...")

start = time.time()

model = build_sam3_image_model(
    checkpoint_path=CHECKPOINT_PATH,
    load_from_HF=False,
)

print(f"Modelo cargado en {time.time() - start:.2f} segundos")

# ============================================================
# CARGAR IMAGEN
# ============================================================

print("\nCargando imagen...")

image = Image.open(IMAGE_PATH).convert("RGB")

width, height = image.size

print(f"Imagen: {width} x {height}")

# ============================================================
# CREAR PROCESSOR
# ============================================================

processor = Sam3Processor(
    model,
    confidence_threshold=0.5
)

# ============================================================
# PROCESAR IMAGEN
# ============================================================

print("\nProcesando imagen...")

start = time.time()

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    inference_state = processor.set_image(image)

print(f"set_image: {time.time() - start:.2f} segundos")

# ============================================================
# PROMPT
# ============================================================

prompt = "leather pieces"

print(f"\nPrompt: '{prompt}'")

start = time.time()

with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    inference_state = processor.set_text_prompt(
        state=inference_state,
        prompt="leather pieces"
    )

elapsed = time.time() - start

print(f"Inferencia: {elapsed:.2f} segundos")

# ============================================================
# RESULTADOS
# ============================================================

print("\nResultados:")

for key, value in inference_state.items():

    if hasattr(value, "shape"):
        print(f"{key}: shape={value.shape}")

    elif isinstance(value, list):
        print(f"{key}: {len(value)} elementos")

    else:
        print(f"{key}: {type(value)}")

# ============================================================
# VISUALIZACIÓN
# ============================================================

# ============================================================
# EXTRAER Y GUARDAR LAS PIEZAS DETECTADAS
# ============================================================

print("\nExtrayendo piezas...")

import numpy as np
from PIL import ImageDraw

# Crear carpeta de resultados.
# Se borra entera en cada corrida: así nunca quedan piezas de
# ejecuciones anteriores mezcladas con las de la corrida actual.

#output_dir = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3/resultados"
output_dir = r"C:\PlantaCuero\PlantaCuero\sam3\resultados"

if os.path.exists(output_dir):
    shutil.rmtree(output_dir)

os.makedirs(output_dir)

# Obtener máscaras, cajas y scores
masks = inference_state["masks"]
boxes = inference_state["boxes"]
scores = inference_state["scores"]

# Pasar datos a CPU
masks = masks.float().cpu().numpy()
boxes = boxes.float().cpu().numpy()
scores = scores.float().cpu().numpy()

print(f"\nSAM3 detectó {len(masks)} piezas")

# ============================================================
# PREPARAR BASE DE DATOS DE PIEZAS
# ============================================================

database = []

for i in range(len(masks)):

    # Máscara de la pieza
    mask = masks[i, 0]

    # Bounding box
    box = boxes[i]

    # Score
    score = scores[i]

    # Coordenadas de la caja
    x1, y1, x2, y2 = box.astype(int)

    # Limitar coordenadas a la imagen
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image.width, x2)
    y2 = min(image.height, y2)

    # Imagen original como array
    img_array = np.array(image)

    # Recortar utilizando la bounding box
    roi = img_array[y1:y2, x1:x2].copy()

    # Recortar también la máscara
    mask_roi = mask[y1:y2, x1:x2]
    # ============================================================
    #  CARACTERÍSTICAS GEOMÉTRICAS
    # ============================================================

    mask_uint8 = (mask_roi > 0.5).astype(np.uint8) * 255

    contours, _ = cv2.findContours(
        mask_uint8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    area = 0.0
    perimeter = 0.0
    aspect_ratio = 0.0

    if len(contours) > 0:

        contour = max(contours, key=cv2.contourArea)

        area = float(cv2.contourArea(contour))
        perimeter = float(cv2.arcLength(contour, True))

        bx, by, bw, bh = cv2.boundingRect(contour)

        aspect_ratio = float(bw / bh) if bh > 0 else 0

        print(
            f"Pieza {i+1}: "
            f"area={area:.1f}, "
            f"perimetro={perimeter:.1f}, "
            f"aspect_ratio={aspect_ratio:.3f}"
        )

    # Aplicar máscara: todo lo que NO sea pieza se vuelve negro
    roi[mask_roi < 0.5] = 0

    # Convertir nuevamente a PIL
    roi_image = Image.fromarray(roi.astype(np.uint8))

    # Nombre
    filename = f"pieza_{i+1:02d}.png"

    output_path = os.path.join(output_dir, filename)

    # Guardar
    roi_image.save(output_path)
    # ============================================================
    # GUARDAR MÁSCARA
    # ============================================================

    mask_filename = f"mascara_{i+1:02d}.png"

    mask_output_path = os.path.join(
        output_dir,
        mask_filename
    )

    mask_uint8 = (mask_roi > 0.5).astype(np.uint8) * 255

    mask_image = Image.fromarray(mask_uint8)

    mask_image.save(mask_output_path)

    print(f"Máscara guardada: {mask_output_path}")

    print(
        f"Pieza {i+1}: "
        f"box=({x1},{y1},{x2},{y2}), "
        f"score={score:.3f} -> {output_path}"
    )

    database.append({
        "id": i + 1,
        "score": float(score),
        "box": [int(x1), int(y1), int(x2), int(y2)],
        "area": area,
        "perimetro": perimeter,
        "aspect_ratio": aspect_ratio,
        "pieza": filename,
        "mascara": mask_filename,
    })


# ============================================================
# GUARDAR IMAGEN COMPLETA CON LAS CAJAS
# ============================================================

visual = image.copy()
draw = ImageDraw.Draw(visual)

for i, box in enumerate(boxes):

    x1, y1, x2, y2 = box.astype(int)

    draw.rectangle(
        [x1, y1, x2, y2],
        outline="red",
        width=5
    )

    draw.text(
        (x1, max(0, y1 - 25)),
        f"ID {i+1} ({scores[i]:.2f})",
        fill="red"
    )

visual_path = os.path.join(
    output_dir,
    "resultado_completo.png"
)

visual.save(visual_path)

# ============================================================
# MANIFIESTO DE LA CORRIDA
# ============================================================

json_path = os.path.join(output_dir, "piezas.json")

with open(json_path, "w") as f:
    json.dump(database, f, indent=2)

print(f"\nManifiesto guardado: {json_path}")

print("\n" + "=" * 60)
print("RESULTADO")
print("=" * 60)
print(f"Piezas detectadas: {len(masks)}")
print(f"Resultados guardados en:")
print(output_dir)
print(f"\nImagen completa: {visual_path}")
print("\nPrueba terminada.")
