# Leather Classifier

**Sistema automatizado de identificación y clasificación de piezas de cuero mediante visión artificial.**

---

## Tabla de contenido

1. [Descripción del proyecto](#descripción-del-proyecto)
2. [Funcionalidades](#funcionalidades)
3. [Requisitos del sistema](#requisitos-del-sistema)
4. [Estructura del proyecto](#estructura-del-proyecto)
5. [Instalación y configuración](#instalación-y-configuración)
6. [Configuración del modelo SAM3](#configuración-del-modelo-sam3)
7. [Adquisición de imágenes mediante cámara Basler (integración futura)](#adquisición-de-imagenes-mediante-cámara-Basler)
8. [Ejecución de la aplicación](#ejecución-de-la-aplicación)
9. [Almacenamiento de referencias](#almacenamiento-de-referencias)
10. [Registros y manejo de errores](#registros-y-manejo-de-errores)
11. [Solución de problemas](#solución-de-problemas)
12. [Tecnologías y librerías utilizadas](#tecnologías-y-librerías-utilizadas)

---

## 1. Descripción del proyecto

Leather Classifier es un sistema desarrollado para automatizar la identificación y clasificación de piezas de cuero mediante técnicas de visión artificial e inteligencia artificial.

La aplicación utiliza el modelo **Segment Anything Model 3 (SAM3)** para procesar imágenes, identificar las piezas presentes en el área de inspección y extraer la información necesaria para su clasificación.

El sistema está compuesto por dos módulos principales: **Identificación** y **Conteo**, los cuales permiten gestionar las referencias de cuero y realizar el conteo de las piezas detectadas, respectivamente.

El desarrollo contempla una interfaz gráfica que facilita la interacción con el usuario y permite ejecutar las funcionalidades del sistema de manera independiente.

## 2. Funcionalidades

Leather Classifier cuenta con dos módulos principales:

### Módulo de identificación

- Permite registrar y gestionar referencias de bolsos a partir de imágenes de las piezas de cuero asociadas a cada referencia.

- El usuario ingresa la referencia correspondiente y el sistema procesa las imágenes para identificar las piezas y almacenar la información necesaria para su posterior reconocimiento.

- Las referencias se organizan en un catálogo global, en el que cada una cuenta con su propia carpeta y los archivos de información correspondientes.

### Módulo de conteo

- Permite identificar y contabilizar las piezas de cuero presentes en el área de inspección, utilizando las referencias previamente registradas en el catálogo.

- El sistema procesa las imágenes adquiridas por la cámara, compara las piezas detectadas con la información almacenada y acumula los resultados del conteo, organizándolos por referencia.



## 3. Requisitos del sistema

Para ejecutar Leather Classifier se requiere un equipo que cuente con los recursos de hardware y software necesarios para realizar el procesamiento de imágenes mediante SAM3.

### 3.1. Requisitos de hardware

El sistema requiere un equipo con capacidad suficiente para ejecutar el modelo de inteligencia artificial SAM3 y realizar el procesamiento de imágenes mediante GPU.

A partir de las pruebas realizadas durante la ejecución de los módulos de Identificación y Conteo, se observaron los siguientes consumos de memoria:

| Recurso | Requisito / referencia |
|---|---|
| GPU | GPU NVIDIA compatible con CUDA |
| Memoria VRAM | 12 GB (configuración utilizada durante las pruebas) |
| Memoria RAM | Se recomienda disponer de al menos 16 GB |
| Almacenamiento | Espacio suficiente para el entorno de Python, las dependencias, los pesos del modelo SAM3 y los archivos generados por la aplicación. |
| Sistema operativo | Windows de 64 bits |

**Consideraciones sobre memoria:** durante las pruebas, el proceso Python presentó un consumo de memoria física aproximado de 5,08 GB en Identificación y 7,28 GB en Conteo. Estos valores corresponden a mediciones realizadas durante la ejecución de los módulos y no representan el consumo total del equipo. Por esta razón, se recomienda contar con al menos 16 GB de RAM para disponer de recursos adicionales para el sistema operativo y otros procesos.
Adicionalmente, estas mediciones se realizaron con un volumen reducido de piezas y durante periodos cortos de ejecución. Por lo tanto, los consumos registrados no necesariamente representan las necesidades de memoria durante una jornada completa de operación. Es posible que el consumo aumente al procesar mayores cantidades de piezas y mantener el sistema en funcionamiento durante periodos prolongados. Se recomienda considerar esta condición al dimensionar los recursos de hardware para su implementación.


### 3.2. Requisitos del sistema de adquisición de imágenes

Para la futura implementación física de Leather Classifier se seleccionó una cámara industrial Basler, junto con un lente compatible, cuyas características principales se presentan a continuación.

**Cámara seleccionada: Basler ace 2 R a2A2464-77ucBAS**

| Característica | Especificación |
|---|---|
| Fabricante | Basler |
| Modelo | a2A2464-77ucBAS |
| Resolución | 2448 × 2048 píxeles (5 MP) |
| Tipo de sensor | CMOS a color |
| Tipo de obturador | Global Shutter |
| Interfaz de comunicación | USB 3.0 |
| Montura | C-mount |
| Velocidad de adquisición | Hasta 77,7 FPS, según configuración |

**Lente seleccionado: Basler C23-1224-5M**

| Característica | Especificación |
|---|---|
| Fabricante | Basler |
| Modelo | C23-1224-5M |
| Distancia focal | 12 mm |
| Montura | C-mount |
| Resolución compatible | Hasta 5 MP |
| Apertura | F2.4 – F16 |
| Formato de sensor | 2/3" |

**Consideración de implementación:** esta combinación de cámara y lente corresponde a la selección técnica realizada para la futura integración física del sistema. Al momento de documentar esta versión del proyecto, los componentes no se encuentran adquiridos ni instalados; por tanto, su integración y validación física quedan pendientes.

Además, para esta combinación especifica de Camara+Lente, la distancia de trabajo MINIMA necesaria para abarcar el FOV especificado, es de 1.3m (sujeto a pruebas en el momento de la instalación).

### 3.3. Requisitos de software

| Componente | Versión / requisito |
|---|---|
| Sistema operativo | Windows 10/11 de 64 bits |
| Python | Python 3.12 |
| Entorno virtual | `venv` |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| NumPy | 1.26.4 |
| SAM3 | 0.1.0 |
| OpenCV | Instalado en el entorno virtual |
| CUDA | CUDA 12.8 para la compilación de PyTorch utilizada |

Las versiones indicadas corresponden al entorno de desarrollo y pruebas del proyecto. Se recomienda conservar las versiones de las dependencias registradas en `requirements.txt` para evitar incompatibilidades, especialmente entre NumPy, PyTorch, Torchvision y SAM3.

**Nota sobre la futura integración de la cámara:** si se implementa la adquisición de imágenes mediante la cámara Basler seleccionada, será necesario incorporar el software pylon de Basler y la biblioteca `pypylon` para Python. Estos componentes permitirán establecer la comunicación con la cámara y obtener las imágenes desde la aplicación.

La biblioteca `pypylon` permite entregar las imágenes como arreglos NumPy, que posteriormente pueden procesarse mediante OpenCV y SAM3. Su instalación, configuración y validación deberán realizarse durante la integración del hardware.


### 3.3. Consideraciones adicionales

- Es necesario disponer de una GPU NVIDIA compatible con la versión de CUDA utilizada por PyTorch.
- Los pesos del modelo SAM3 (`sam3.pt`) deben estar disponibles localmente para permitir su carga y ejecución.
- La aplicación requiere que las dependencias estén instaladas en el entorno virtual del proyecto.
- Los módulos Identificación y Conteo deben ejecutarse de manera independiente, evitando su ejecución simultánea.

## 4. Estructura del proyecto

El proyecto Leather Classifier está organizado en diferentes directorios y archivos que contienen los módulos principales de la aplicación, los recursos necesarios para su funcionamiento, los archivos del modelo SAM3 y los resultados obtenidos durante las etapas de desarrollo, entrenamiento y validación.

A continuación, se describe la organización general del repositorio:

```text
PlantaCuero/
│
├── assets/
├── auditoria_separabilidad/
├── Bolsos/
├── catalogo/
├── catalogo_new/
├── examples/
├── images/
├── logs/
├── resultados_referencias/
├── sam3/
├── scripts/
├── test/
├── videos/
│
├── app.py
├── gui.py
├── Identificacion.py
├── Conteo.py
├── logger_config.py
├── comparar_formas.py
├── Prueba_camara.py
├── auditar_separabilidad.py
├── contar_video.py
├── contar_video2.py
├── Guardar_video.py
├── reconocer_piezas.py
├── reconocer_tiemporeal.py
├── test_image_2.py
├── test_image.py
├── test_sam3.py
│
├── requirements.txt
├── pyproject.toml
├── README_LeatherClassifier.md
├── sam3.pt
└── ...
```

### 4.1. Directorios del proyecto

| Directorio | Descripción |
|---|---|
| `Bolsos/` | Contiene el catálogo de referencias de bolsos utilizado por el módulo de Identificación. Cada referencia cuenta con una carpeta individual que se crea durante el proceso de identificación y permite almacenar los recursos asociados. |
| `catalogo/` | Corresponde al catálogo utilizado en las primeras versiones de los códigos `reconocer_piezas.py` y `reconocer_tiemporeal.py`. Se conserva como parte del desarrollo anterior y para dar continuidad a los procesos de experimentación y posibles reentrenamientos. |
| `catalogo_new/` | Directorio temporal generado durante la ejecución de `reconocer_tiemporeal.py`. Se utiliza para comprobar el reconocimiento y la generación de registros durante las pruebas. |
| `examples/` | Contiene ejemplos y recursos de referencia incluidos en el repositorio de SAM3. |
| `images/` | Almacena imágenes utilizadas durante las primeras etapas de desarrollo y entrenamiento de los códigos de reconocimiento. |
| `assets/` | Contiene recursos visuales utilizados durante el desarrollo y las pruebas, como imágenes de eficiencia, ejemplos de reconocimiento de objetos mediante SAM3 y videos demostrativos. |
| `logs/` | Almacena los registros de ejecución de la aplicación. Incluye el archivo `PlantaCuero.log`, donde se registran eventos y errores relevantes. |
| `resultados_referencias/` | Contiene resultados generados durante los procesos de desarrollo y entrenamiento relacionados con las referencias. |
| `auditoria_separabilidad/` | Almacena los resultados generados por el proceso de auditoría de separabilidad. Este proceso permite obtener características utilizadas para analizar y comparar las referencias. |
| `sam3/` | Contiene el repositorio del modelo SAM3, incluyendo código fuente, ejemplos, herramientas, pruebas y otros recursos utilizados durante la experimentación y adaptación del modelo. |
| `sam3.egg-info/` | Contiene metadatos asociados a la instalación y distribución del paquete SAM3, incluyendo información sobre sus dependencias y archivos del paquete. |
| `scripts/` | Contiene scripts auxiliares y herramientas de evaluación del repositorio SAM3. Incluye el subdirectorio `eval/`, organizado en las carpetas `gold`, `silver` y `veval`, cada una con sus respectivos códigos y archivos README. |
| `test/` | Contiene pruebas automatizadas del repositorio SAM3, relacionadas con el funcionamiento de componentes internos del modelo. |
| `videos/` | Almacena videos utilizados durante las pruebas y el desarrollo. |

### 4.2. Archivos y códigos de desarrollo

El proyecto también incluye diferentes archivos Python utilizados durante el desarrollo, experimentación y validación de los métodos de reconocimiento y clasificación.

Entre ellos se encuentran:

- `auditar_separabilidad.py`: obtiene características de las referencias y realiza análisis de separabilidad. Contiene funciones utilizadas por otros códigos del proyecto.
- `reconocer_piezas.py`: corresponde a una de las primeras implementaciones del reconocimiento de piezas.
- `reconocer_tiemporeal.py`: implementa el reconocimiento en tiempo real y utiliza recursos del catálogo original durante las pruebas de reconocimiento en tiempo real.

Los archivos anteriores forman parte de las etapas de desarrollo y experimentación que dieron origen a la implementación actual de Leather Classifier.

**Nota:** el repositorio conserva tanto los recursos utilizados por la aplicación como los archivos de experimentación, entrenamiento y pruebas. Por lo tanto, no todos los directorios y scripts son necesarios para la ejecución habitual de la interfaz gráfica.


### 4.3. Archivos principales

| Archivo | Descripción |
|---|---|
| `app.py` | Archivo de aplicación principal. |
| `gui.py` | Implementa la interfaz gráfica de usuario. |
| `Identificacion.py` | Contiene la lógica correspondiente al módulo de identificación de referencias. |
| `Conteo.py` | Contiene la lógica correspondiente al módulo de conteo de piezas. |
| `logger_config.py` | Configura el sistema de registro de eventos y errores de la aplicación. |
| `Prueba_camara.py` | Script auxiliar para realizar pruebas relacionadas con la adquisición de imágenes. |
| `requirements.txt` | Registra las dependencias y versiones de las librerías instaladas en el entorno de Python. |
| `pyproject.toml` | Contiene la configuración del proyecto Python y sus dependencias o metadatos asociados. |

**Nota:** los directorios y archivos auxiliares de desarrollo, entrenamiento y experimentación se conservan como parte del historial técnico del proyecto. No todos son necesarios para la ejecución habitual de la aplicación.

## 5. Instalación y configuración

Para ejecutar Leather Classifier en un equipo nuevo, es necesario preparar el entorno de Python, instalar las dependencias del proyecto y configurar los archivos requeridos para el funcionamiento del modelo SAM3.

### 5.1. Descarga del repositorio

Descargar el repositorio de Leather Classifier desde GitHub y ubicarlo en el directorio de trabajo del equipo.

Una vez descargado, abrir una terminal en la carpeta raíz del proyecto.

https://github.com/natabalcazar-gif/PlantaCuero


### 5.2. Creación del entorno virtual

El proyecto utiliza un entorno virtual de Python para mantener aisladas las dependencias y evitar conflictos con otras instalaciones de librerías presentes en el equipo.

El entorno virtual no se incluye como parte del repositorio. Por esta razón, debe crearse nuevamente en cada equipo donde se instale el proyecto.

Desde la terminal, ejecutar:

```bash
python -m venv .venv
```

Activar el entorno virtual:

```powershell
.venv\Scripts\activate
```

Una vez activado, la terminal debe mostrar el nombre del entorno virtual (`.venv`).

### 5.3. Instalación de dependencias

El proyecto dispone del archivo `requirements.txt`, que contiene las versiones de las librerías utilizadas en el entorno de desarrollo.

Con el entorno virtual activado, instalar las dependencias mediante:

```bash
python -m pip install -r requirements.txt
```

**Nota:** La instalación de componentes como PyTorch, Torchvision y SAM3 puede requerir instrucciones adicionales según la versión de Python, la configuración de CUDA y la forma en que se encuentre incluida la dependencia de SAM3 en el proyecto. Se deben seguir las indicaciones específicas de instalación cuando corresponda.

### 5.4. Secuencia de desarrollo y validación de los códigos

Durante el desarrollo del proyecto se realizaron diferentes pruebas mediante scripts individuales, siguiendo una secuencia que permitió comprobar progresivamente las funcionalidades e identificar problemas de compatibilidad entre las librerías utilizadas.

La secuencia de referencia fue:

1. `test_sam3.py`
2. `test_image.py`
3. `test_image_2.py`
4. `comparar_formas.py`
5. `contar_video.py`
6. `contar_video2.py`
7. `auditar_separabilidad.py`
8. `reconocer_piezas.py`
9. `reconocer_tiemporeal.py`

Esta secuencia también se utilizó como referencia durante la preparación del entorno en un equipo nuevo, debido a los conflictos de compatibilidad identificados entre algunas dependencias durante el desarrollo.

Sin embargo, estos scripts corresponden al proceso de desarrollo y validación de componentes individuales; **no es necesario ejecutarlos todos cada vez que se instala el proyecto**, siempre que las dependencias se hayan instalado correctamente y el entorno se encuentre configurado.

Si durante una instalación nueva se presentan errores en el procesamiento de imágenes, la extracción de características, el almacenamiento de referencias o la gestión de catálogos, se recomienda revisar y probar primero los scripts individuales relacionados con la funcionalidad que presenta el inconveniente, antes de realizar pruebas desde la interfaz gráfica.

Estas verificaciones deben realizarse preferiblemente con imágenes y datos de prueba, evitando modificar o sobrescribir el catálogo de referencias utilizado por la aplicación.

Una vez completada la instalación y configuración, se puede continuar con la descarga y ubicación de los pesos del modelo SAM3, descrita en el apartado siguiente.


## 6. Configuración del modelo SAM3

Leather Classifier utiliza **Segment Anything Model 3 (SAM3)** para realizar la segmentación y el reconocimiento de piezas de cuero mediante visión artificial.

Para su funcionamiento, se requieren los pesos preentrenados del modelo (`sam3.pt`), los cuales no se encuentran incluidos en el repositorio de GitHub debido a su tamaño (aproximadamente 3,45 GB). Por esta razón, deben descargarse por separado desde Hugging Face.

### 6.1. Descarga de los pesos del modelo

Los pesos del modelo SAM3 se encuentran disponibles en Hugging Face. Para obtenerlos:

1. Ingresar al repositorio oficial de SAM3 en Hugging Face.
2. Consultar las condiciones de acceso y aceptar los términos correspondientes, si se solicitan.
3. Descargar el archivo `sam3.pt`.

**Fuente de descarga:** [SAM3 en Hugging Face](https://huggingface.co/facebook/sam3)

### 6.2. Ubicación de los pesos

Una vez descargado, copiar el archivo `sam3.pt` directamente en el directorio raíz del proyecto `PlantaCuero`.

La estructura debe quedar organizada de la siguiente manera:

```text
PlantaCuero/
│
├── app.py
├── logger_config.py
├── sam3.pt
│
├── Bolsos/
└── ...
```

Es importante conservar el nombre original del archivo y mantenerlo en esta ubicación, ya que los scripts utilizan la ruta configurada para cargar los pesos del modelo.

### 6.3. Verificación de la configuración

Antes de ejecutar Leather Classifier, comprobar que:

- El archivo `sam3.pt` se encuentre en la raíz de `PlantaCuero`.
- El nombre del archivo y la ruta de acceso coincidan con los configurados en el código.
- El entorno virtual tenga instaladas las dependencias necesarias para ejecutar SAM3.
- PyTorch pueda reconocer la GPU NVIDIA y utilizar CUDA, de acuerdo con la configuración del equipo.

Una vez completadas estas verificaciones, el modelo estará disponible para ser cargado por la aplicación durante su ejecución.

## 7. Adquisición de imágenes mediante cámara Basler

Para una futura implementación física de Leather Classifier se seleccionó una cámara industrial **Basler ace 2 a2A2464-77ucBAS**, junto con un lente **Basler C23-1224-5M de 12 mm**, de acuerdo con los requerimientos del área de inspección y las dimensiones de las piezas de cuero.

La versión actual del prototipo realiza la adquisición de imágenes mediante OpenCV. Por lo tanto, para incorporar la cámara Basler será necesario adaptar el módulo de adquisición de imágenes, debido a que estos dispositivos utilizan el software **Basler pylon** y su biblioteca de integración para Python, **pypylon**.

La integración permitirá utilizar la cámara industrial como fuente de imágenes para el sistema, conservando las etapas posteriores de procesamiento y reconocimiento mediante SAM3.

### 7.1. Requisitos para la integración

Para incorporar la cámara Basler al proyecto se deberán realizar las siguientes actividades:

1. **Instalación de Basler pylon:** descargar e instalar el software pylon, necesario para la detección, configuración y comunicación con la cámara.

2. **Instalación de pypylon:** instalar la biblioteca de Python `pypylon` dentro del entorno virtual del proyecto, para permitir la comunicación con la cámara desde los scripts de Python.

3. **Detección y conexión de la cámara:** implementar la adquisición mediante pypylon y verificar que el dispositivo sea detectado y pueda establecer comunicación correctamente.

4. **Configuración de parámetros de adquisición:** establecer los parámetros de captura requeridos, como resolución, tiempo de exposición, frecuencia de adquisición y formato de imagen, de acuerdo con las condiciones de operación.

5. **Conversión de imágenes:** adaptar las imágenes adquiridas al formato de matrices compatible con OpenCV (NumPy), para permitir su procesamiento mediante las herramientas existentes.

6. **Integración con SAM3:** entregar las imágenes adquiridas al flujo de procesamiento de Leather Classifier, conservando las etapas de segmentación, identificación y conteo implementadas en el proyecto.

### 7.2. Consideraciones de integración

La incorporación de la cámara Basler requiere modificar la sección del código encargada de adquirir las imágenes, sustituyendo el mecanismo actual de captura por la interfaz proporcionada por pypylon.

Las etapas posteriores de procesamiento de imágenes y ejecución del modelo SAM3 podrán conservarse, siempre que las imágenes entregadas mantengan las características y el formato esperados por los módulos existentes.

La configuración definitiva de la cámara, incluyendo sus parámetros de adquisición, deberá validarse durante la implementación física, teniendo en cuenta la distancia de trabajo, el campo de visión, la iluminación y las condiciones reales de operación.

**Nota:** La cámara y el lente fueron seleccionados técnicamente para el diseño propuesto, pero su adquisición e instalación física no forman parte de la versión actual del prototipo. Por tanto, los pasos descritos corresponden a las actividades requeridas para una futura integración.

## 8. Ejecución de la aplicación

Una vez instalado el proyecto, configurado el entorno virtual y descargados los pesos del modelo SAM3, se puede iniciar Leather Classifier desde PowerShell.

1. Abrir PowerShell y ubicarse en el directorio raíz del proyecto `PlantaCuero`.
2. Activar el entorno virtual:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Ejecutar el archivo principal de la aplicación:

   ```bash
   python app.py
   ```

Al iniciar, se despliega la interfaz gráfica de Leather Classifier, que presenta dos opciones principales:

- **Identificación:** permite registrar nuevas referencias de bolsos y gestionar las referencias existentes mediante el procesamiento de imágenes de las piezas de cuero.
- **Conteo:** permite realizar la detección y contabilización de piezas de cuero utilizando las referencias previamente almacenadas.

El usuario puede ingresar al módulo requerido seleccionando el botón correspondiente en la interfaz gráfica.

**Importante:** los módulos Identificación y Conteo no deben ejecutarse simultáneamente. La aplicación controla el acceso a estas funcionalidades para evitar conflictos durante su ejecución.

---

## 9. Almacenamiento de referencias

Leather Classifier utiliza la carpeta `Bolsos/` como directorio principal para almacenar las referencias de los bolsos y las imágenes de las piezas asociadas a cada una.

La gestión de este catálogo se realiza desde el módulo **Identificación**, que permite registrar nuevas referencias y acceder a las existentes para realizar modificaciones.

### 9.1. Organización del catálogo

Dentro de `Bolsos/` se crea una carpeta individual para cada referencia, identificada mediante su código REF. En cada carpeta se almacenan las imágenes de las piezas identificadas y un archivo `catalogo.json`, que contiene la información asociada a cada una.

La estructura general es la siguiente:

```text
PlantaCuero/
│
└── Bolsos/
    │
    ├── REF-1038824/
    │   ├── Pieza-001.png
    │   ├── Pieza-002.png
    │   ├── Pieza-003.png
    │   ├── ...
    │   └── catalogo.json
    │
    ├── REF-1038825/
    │   ├── Pieza-001.png
    │   ├── Pieza-002.png
    │   ├── ...
    │   └── catalogo.json
    │
    └── ...
```

Los nombres de las carpetas corresponden a los códigos REF ingresados durante el proceso de identificación. Las imágenes se almacenan con nombres consecutivos siguiendo la nomenclatura `Pieza-XXX.png`.

### 9.2. Archivo catalogo.json

Cada carpeta de referencia contiene un archivo `catalogo.json`, estructurado en formato JSON, que almacena los datos de las piezas registradas.

La información se organiza mediante una lista denominada `referencias`, donde cada elemento corresponde a una pieza e incluye los siguientes campos:

| Campo | Descripción |
|---|---|
| `ref` | Código de referencia del bolso al que pertenece la pieza. |
| `mascara` | Nombre del archivo de imagen asociado a la pieza. |
| `largo` | Longitud calculada de la pieza. |
| `ancho` | Ancho calculado de la pieza. |
| `area` | Área calculada de la pieza. |
| `vistas` | Número de vistas registradas para la pieza. |

Las dimensiones y el área corresponden a las características geométricas obtenidas durante el proceso de identificación. Estos valores se almacenan como datos numéricos para facilitar su consulta y utilización en los procesos posteriores.

La estructura general del archivo es la siguiente:

```json
{
    "referencias": [
        {
            "ref": "REF-1038824",
            "mascara": "Pieza-001.png",
            "largo": 368.03,
            "ancho": 156.25,
            "area": 53381.1,
            "vistas": 1
        }
    ]
}
```

*Nota: los valores del ejemplo son ilustrativos y corresponden a una pieza de una referencia registrada.*

### 9.3. Gestión y utilización de las referencias

Desde el módulo **Identificación** se pueden realizar las siguientes operaciones:

- **Registro de nuevas referencias:** permite ingresar un código REF y crear su carpeta correspondiente para almacenar las imágenes y la información de las piezas identificadas.
- **Consulta de referencias existentes:** permite acceder a las referencias previamente registradas.
- **Edición de referencias:** permite gestionar y actualizar las referencias existentes mediante las opciones disponibles en el módulo.

El módulo **Conteo** utiliza el catálogo almacenado en `Bolsos/` para consultar las referencias y sus características, que sirven como información de referencia durante el proceso de identificación y contabilización de piezas.

Esta estructura permite mantener organizadas las imágenes y sus datos asociados, facilitando la administración del catálogo y su utilización por los diferentes módulos de la aplicación.

## 10. Registros y manejo de errores

Leather Classifier utiliza un sistema de registro (*logging*) implementado en `logger_config.py`, que permite almacenar eventos relevantes durante la ejecución de la aplicación.

Los registros se guardan automáticamente en:

```text
logs/
└── PlantaCuero.log
```

El sistema registra principalmente:

- Inicio y finalización de los módulos Identificación y Conteo.
- Carga del modelo SAM3.
- Apertura de la cámara y errores de adquisición.
- Errores durante la ejecución de los procesos.

Se utilizan los niveles `INFO`, `WARNING` y `ERROR` para clasificar los eventos según su importancia. Los archivos de registro cuentan con rotación automática para controlar su tamaño y conservar registros anteriores.

## 11. Solución de problemas

Ante inconvenientes durante la ejecución de Leather Classifier, se recomienda realizar las siguientes verificaciones:

| Problema | Verificación recomendada |
|---|---|
| La aplicación no inicia | Verificar que el entorno virtual esté activo y que las dependencias estén instaladas. |
| SAM3 no carga | Comprobar la ubicación de `sam3.pt` y la configuración de PyTorch y CUDA. |
| No se detecta la cámara | Verificar la conexión y la configuración del dispositivo de captura. |
| No se reconocen correctamente las piezas | Revisar las condiciones de iluminación y las imágenes de referencia almacenadas. |
| No se encuentran las referencias | Verificar la estructura de carpetas dentro de `Bolsos/` y la existencia de los archivos `catalogo.json`. |
| La aplicación presenta errores durante la ejecución | Consultar `logs/PlantaCuero.log` para identificar el evento o proceso que generó el inconveniente. |

Si el problema persiste, se recomienda probar individualmente el script relacionado con la funcionalidad afectada, antes de realizar nuevas pruebas desde la interfaz gráfica.

## 12. Tecnologías y librerías utilizadas

El desarrollo de Leather Classifier integra las siguientes tecnologías y herramientas:

| Tecnología / librería | Utilización |
|---|---|
| **Python** | Lenguaje de programación principal. |
| **SAM3** | Segmentación y reconocimiento de piezas mediante inteligencia artificial. |
| **PyTorch** | Ejecución del modelo de inteligencia artificial. |
| **Torchvision** | Herramientas complementarias para procesamiento de imágenes y modelos de visión artificial. |
| **OpenCV** | Captura y procesamiento de imágenes y video. |
| **NumPy** | Operaciones numéricas y manipulación de matrices e imágenes. |
| **Tkinter** | Desarrollo de la interfaz gráfica de usuario. |
| **JSON** | Almacenamiento de información y características de las referencias. |
| **Logging** | Registro de eventos y manejo de errores. |
| **CUDA** | Aceleración del procesamiento mediante GPU NVIDIA. |
| **Git y GitHub** | Control de versiones y almacenamiento del código fuente. |

**Herramientas previstas para la futura integración de cámara:**

- **Basler pylon:** software para configuración y adquisición de imágenes mediante cámaras Basler.
- **pypylon:** biblioteca de Python para la comunicación con cámaras Basler.

Adicionalmente, el proyecto incluye el archivo `requirements.txt`, que contiene las dependencias de Python y sus versiones registradas en el entorno de desarrollo, facilitando la instalación y configuración del proyecto en otros equipos.