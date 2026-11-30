import torch
import os
from sam3.model_builder import build_sam3_video_predictor


print("=" * 60)
print("TEST SAM3")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("GPUs:", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(f"GPU {i}:", torch.cuda.get_device_name(i))

#checkpoint = "/home/centralviaterrestre/Natalia/PlantaCuero/sam3.pt"
checkpoint = "C:/PlantaCuero/PlantaCuero/sam3.pt"


if not os.path.isfile(checkpoint):
    raise FileNotFoundError(f"No se encontro el checkpoint: {checkpoint}")
    
print("\nCargando SAM3...")
print("Checkpoint:", checkpoint)

#gpus_to_use = list(range(torch.cuda.device_count()))
gpus_to_use = [0]

print("GPUs que usará SAM3:", gpus_to_use)

predictor = build_sam3_video_predictor(
    checkpoint_path=checkpoint,
    gpus_to_use=gpus_to_use,
)

print("\n" + "=" * 60)
print("SAM3 CARGADO CORRECTAMENTE")
print("=" * 60)

print("GPU actual:", torch.cuda.current_device())

for i in range(torch.cuda.device_count()):
    print(
        f"GPU {i} memoria:",
        round(torch.cuda.memory_allocated(i) / 1024**3, 2),
        "GB"
    )

predictor.shutdown()

print("\nPrueba terminada.")
