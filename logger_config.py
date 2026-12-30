
import logging
import os
from logging.handlers import RotatingFileHandler

# Directorio de logs
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOG_DIR, "PlantaCuero.log")

def configurar_logger():

    logger = logging.getLogger("PlantaCuero")
    logger.setLevel(logging.INFO)

    # Evitar agregar handlers repetidos
    if logger.handlers:
        return logger

    # Formato de los registros
    formato = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Archivo LOG con rotación
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8"
    )

    file_handler.setFormatter(formato)
    logger.addHandler(file_handler)

    # También mostrar registros en terminal
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formato)
    logger.addHandler(console_handler)

    return logger


logger = configurar_logger()

## En cualquier archivo del proyecto donde se necesite registrar eventos, se importa el logger:
## from logger_config import logger
## Y en lugar de utilizar únicamente print(), utilizas los niveles de logging.