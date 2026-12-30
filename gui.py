import os
import sys
import subprocess
import tkinter as tk
from tkinter import messagebox
import threading #Para crear hilos
import cv2
from PIL import Image, ImageTk

from logger_config import logger

# Creamos hilos para ejecutar independientemente los codigos, asi la interfaz grafica se corre independientemente de los codigos de 
#identificacion y conteo y asi el procesamiento continua mientras Tkinter sigue atendiendo a la interfaz; de no ser asi, si el analisis es muy pesado, 
#la interfaz podria quedarse congelada mientras termina el analisis.


# Carpeta donde está este archivo (los otros .py deben estar en la misma carpeta)
CARPETA = os.path.dirname(os.path.abspath(__file__))


class Menu:
    def __init__(self, master):
        self.master = master
        self.master.title("Leather Classifier")
        self.master.geometry("1400x850")
        self.master.configure(bg="gray20")

        self.procesos = {}

        self.hilo_id = None
        self.hilo_conteo = None


        # Contenedor principal
        self.contenedor_principal = tk.Frame(
            self.master,
            bg="gray20"
        )
        self.contenedor_principal.pack(fill="both", expand=True)

        # Panel izquierdo: menú
        self.panel_menu = tk.Frame(
            self.contenedor_principal,
            bg="gray30",
            width=300
        )
        self.panel_menu.pack(side="left", fill="y")
        self.panel_menu.pack_propagate(False)

        tk.Label(
            self.panel_menu,
            text="Leather Classifier",
            bg="gray30",
            fg="white",
            font=("Arial", 24, "bold")
        ).pack(pady=(60, 15))

        tk.Label(
            self.panel_menu,
            text="Seleccione una opción",
            bg="gray30",
            fg="white",
            font=("Arial", 13)
        ).pack(pady=20)

        tk.Button(
            self.panel_menu,
            text="Identificación",
            font=("Arial", 16),
            bg="teal",
            fg="white",
            command=self.abrir_Identificacion
        ).pack(pady=15, padx=20, fill="x", ipady=15)

        tk.Button(
            self.panel_menu,
            text="Conteo",
            font=("Arial", 16),
            bg="firebrick",
            fg="white",
            command=self.iniciar_conteo
        ).pack(pady=15, padx=20, fill="x", ipady=15)

        # Panel derecho: contenido dinámico
        self.panel_contenido = tk.Frame(
            self.contenedor_principal,
            bg="gray20"
        )
        self.panel_contenido.pack(
            side="right",
            fill="both",
            expand=True
        )

        self.master.protocol("WM_DELETE_WINDOW", self.cerrar)



    def ejecutar(self, archivo):
        ruta = os.path.join(CARPETA, archivo)

        # Evitar iniciar conteo mientras identificación sigue ejecutándose
        if (
            archivo == "Conteo.py"
            and self.hilo_id is not None
            and self.hilo_id.is_alive()
        ):
            messagebox.showwarning(
                "Identificación en ejecución",
                "Espere a que finalice la identificación antes de iniciar el conteo."
            )
            return



        if not os.path.exists(ruta):
            messagebox.showerror("Error", f"No se encontró {archivo} en:\n{CARPETA}")
            return

        # Si ya está corriendo, no lo abre otra vez
        proc = self.procesos.get(archivo)
        if proc is not None and proc.poll() is None:
            messagebox.showinfo("Aviso", f"{archivo} ya está en ejecución.")
            return

        # sys.executable = el mismo Python que ejecuta este menú
        self.procesos[archivo] = subprocess.Popen(
            [sys.executable, ruta], cwd=CARPETA
        )





    def abrir_Identificacion(self):

        # No permitir identificación mientras corre el conteo
        if self.hilo_conteo is not None and self.hilo_conteo.is_alive():

            logger.warning(
                "Intento de iniciar Identificación mientras Conteo estaba en ejecución."
            )
            
            messagebox.showwarning(
                "Conteo en ejecución",
                "Espere a que finalice el conteo antes de iniciar la identificación."
            )
            return
    
        # Limpiar contenido anterior del panel derecho
        for widget in self.panel_contenido.winfo_children():
            widget.destroy()

        # Estado de identificación
        # Se usa un evento para solicitar que el proceso se detenga cuando se presione el boton de finalizar 
        self.detener_id = threading.Event()

        # Título
        tk.Label(
            self.panel_contenido,
            text="IDENTIFICACIÓN DE PIEZAS",
            font=("Arial", 22, "bold"),
            bg="gray20",
            fg="white"
        ).pack(pady=20)

        # Contenedor de video y controles
        self.contenedor_id = tk.Frame(
            self.panel_contenido,
            bg="gray20"
        )
        self.contenedor_id.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        # Panel izquierdo: video
        self.panel_video = tk.Frame(
            self.contenedor_id,
            bg="gray20"
        )
        self.panel_video.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.label_video = tk.Label(
            self.panel_video,
            bg="black"
        )
        self.label_video.pack(
            fill="both",
            expand=True
        )

        # Panel derecho: controles
        self.panel_controles = tk.Frame(
            self.contenedor_id,
            bg="gray30",
            width=250
        )
        self.panel_controles.pack(
            side="right",
            fill="y",
            padx=15
        )
        self.panel_controles.pack_propagate(False)

        tk.Label(
            self.panel_controles,
            text="Referencia",
            font=("Arial", 14),
            bg="gray30",
            fg="white"
        ).pack(pady=(30, 5))

        self.entrada_ref = tk.Entry(
            self.panel_controles,
            font=("Arial", 14),
            justify="center"
        )
        self.entrada_ref.pack(padx=15, fill="x")

        self.estado_id = tk.Label(
            self.panel_controles,
            text="Esperando referencia...",
            font=("Arial", 11),
            bg="gray30",
            fg="white",
            wraplength=210
        )
        self.estado_id.pack(pady=25, padx=10)

        self.boton_iniciar = tk.Button(
            self.panel_controles,
            text="Iniciar identificación",
            command=self.iniciar_identificacion
        )
        self.boton_iniciar.pack(
            pady=10,
            padx=15,
            fill="x"
        )

        self.boton_detener = tk.Button(
            self.panel_controles,
            text="Finalizar",
            command=self.detener_identificacion,
            state="disabled"
        )
        self.boton_detener.pack(
            pady=10,
            padx=15,
            fill="x"
        )

        self.resultado_id = tk.Label(
            self.panel_controles,
            text="",
            font=("Arial", 13, "bold"),
            bg="gray30",
            fg="lightgreen",
            wraplength=230,
            justify="center"
        )
        self.resultado_id.pack(pady=25, padx=10)


    def iniciar_identificacion(self):

        #Limpiar el resultado anterior 
        self.resultado_id.config(text="")

        referencia = self.entrada_ref.get().strip().upper()

        if referencia.startswith("REF-"):
            referencia = referencia[4:]

        if not referencia:
            messagebox.showwarning(
                "Referencia requerida",
                "Ingrese una referencia antes de continuar."
            )
            return

        import re

        if not re.fullmatch(r"[A-Z0-9_-]+", referencia):
            messagebox.showerror(
                "Referencia inválida",
                "Ingrese una referencia válida."
            )
            return

        self.detener_id.clear()

        self.entrada_ref.config(state="disabled")
        self.boton_iniciar.config(state="disabled")
        self.boton_detener.config(state="normal")

        self.estado_id.config(
            text=f"Preparando identificación de REF-{referencia}..."
        )

        # Importar el módulo sin ejecutar su main()
        import Identificacion

        #Crea un nuevo hilo 
        self.hilo_id = threading.Thread(
            target=Identificacion.main,
            args=(
                referencia,
                self.mostrar_video,
                self.detener_id,
                self.mostrar_resultado
            ),
            daemon=True
        )

        self.hilo_id.start()

    def iniciar_conteo(self):

        # No permitir conteo mientras corre la identificación
        if self.hilo_id is not None and self.hilo_id.is_alive():

            logger.warning(
                "Intento de iniciar Conteo mientras Identificación estaba en ejecución."
            )
            
            messagebox.showwarning(
                "Identificación en ejecución",
                "Espere a que finalice la identificación antes de iniciar el conteo."
            )
            return
    

        # Evitar iniciar dos conteos simultáneamente
        if self.hilo_conteo is not None and self.hilo_conteo.is_alive():

            logger.warning(
                "Intento de iniciar Conteo cuando ya había otro proceso de Conteo en ejecución."
            )
            
            messagebox.showinfo(
                "Conteo en ejecución",
                "El conteo ya está en ejecución."
            )
            return

        #Crear el evento de detencion
        self.evento_detener_conteo = threading.Event()

        # Limpiar el panel de contenido
        for widget in self.panel_contenido.winfo_children():
            widget.destroy()

        # Título
        tk.Label(
            self.panel_contenido,
            text="CONTEO DE PIEZAS",
            font=("Arial", 22, "bold"),
            bg="gray20",
            fg="white"
        ).pack(pady=20)

        # Contenedor de video y controles
        self.contenedor_conteo = tk.Frame(
            self.panel_contenido,
            bg="gray20"
        )
        self.contenedor_conteo.pack(
            fill="both",
            expand=True,
            padx=20,
            pady=10
        )

        # Panel izquierdo: video
        self.panel_video_conteo = tk.Frame(
            self.contenedor_conteo,
            bg="gray20"
        )
        self.panel_video_conteo.pack(
            side="left",
            fill="both",
            expand=True
        )

        self.label_video_conteo = tk.Label(
            self.panel_video_conteo,
            bg="black"
        )
        self.label_video_conteo.pack(
            fill="both",
            expand=True
        )

        # Panel derecho: controles y resumen
        self.panel_controles_conteo = tk.Frame(
            self.contenedor_conteo,
            bg="gray30",
            width=300
        )
        self.panel_controles_conteo.pack(
            side="right",
            fill="y",
            padx=15
        )
        self.panel_controles_conteo.pack_propagate(False)

        # Estado
        self.estado_conteo = tk.Label(
            self.panel_controles_conteo,
            text="Preparando reconocimiento...",
            font=("Arial", 11),
            bg="gray30",
            fg="white",
            wraplength=260
        )
        self.estado_conteo.pack(pady=25, padx=10)

        # Botón finalizar
        self.boton_detener_conteo = tk.Button(
            self.panel_controles_conteo,
            text="Finalizar",
            command=self.detener_conteo,
            state="normal"
        )
        self.boton_detener_conteo.pack(
            pady=10,
            padx=15,
            fill="x"
        )

        # Resumen
        self.resultado_conteo = tk.Label(
            self.panel_controles_conteo,
            text="",
            font=("Consolas", 12),
            bg="gray30",
            fg="lightgreen",
            justify="left",
            wraplength=270
        )
        self.resultado_conteo.pack(
            pady=25,
            padx=10
        )

        # Ejecutar Conteo.py en un hilo independiente
        self.hilo_conteo = threading.Thread(
            target=self.ejecutar_conteo,
            daemon=True
        )

        self.hilo_conteo.start()

    def ejecutar_conteo(self):

        try:
            import Conteo

            Conteo.main(
                callback_resumen=self.mostrar_resumen_conteo,
                callback_video=self.mostrar_video_conteo,
                detener_evento=self.evento_detener_conteo
            )

        except Exception as e:

            self.master.after(
                0,
                lambda error=str(e): messagebox.showerror(
                    "Error en el conteo",
                    error
                )
            )



    def mostrar_resumen_conteo(self, resumen):

        conteo = resumen["conteo"]
        total = resumen["total"]

        texto = "CONTEO TOTAL POR REFERENCIA\n"
        texto += "-" * 40 + "\n"

        if conteo:
            for ref, cantidad in sorted(conteo.items()):
                texto += f"{ref}: {cantidad}\n"
        else:
            texto += "No se contabilizaron piezas.\n"

        texto += "-" * 40 + "\n"
        texto += f"TOTAL DE PIEZAS CONTABILIZADAS: {total}"

        # Actualizar la GUI desde el hilo principal
        self.master.after(
            0,
            lambda: self.actualizar_resumen_conteo(texto)
        )


    def actualizar_resumen_conteo(self, texto):

        if not self.panel_contenido.winfo_exists():
            return

        self.estado_conteo.config(
            text="CONTEO FINALIZADO"
        )

        self.boton_detener_conteo.config(
            state="disabled"
        )

        self.resultado_conteo.config(
            text=texto
        )

    ##===============CONTEO==================#################
    def mostrar_video_conteo(self, frame):

        if not self.panel_video_conteo.winfo_exists():
            return

        self.master.after(
            0,
            lambda f=frame.copy(): self.actualizar_video_conteo(f)
        )

    def actualizar_video_conteo(self, frame):

        if not self.panel_video_conteo.winfo_exists():
            return

        # OpenCV BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        imagen = Image.fromarray(frame)

        imagen = imagen.resize(
            (780, 585),
            Image.Resampling.LANCZOS
        )

        foto = ImageTk.PhotoImage(imagen)

        self.label_video_conteo.configure(image=foto)
        self.label_video_conteo.image = foto


    def detener_conteo(self):

        if self.evento_detener_conteo is not None:
            self.evento_detener_conteo.set()

        self.estado_conteo.config(
            text="Finalizando conteo..."
        )

        self.boton_detener_conteo.config(
            state="disabled"
        )

    ##===============IDENTIFICACION==================#################
    def mostrar_video(self, frame):

        # Esta función recibe imágenes desde el hilo de procesamiento.
        # La actualización visual se realiza en el hilo principal de Tkinter.

        if not self.panel_video.winfo_exists():
            return

        self.master.after(
            0,
            lambda f=frame.copy(): self.actualizar_video(f)
        )


    def actualizar_video(self, frame):

        if not self.panel_video.winfo_exists():
            return

        # OpenCV BGR -> RGB
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        imagen = Image.fromarray(frame)

        # Ajustar al espacio disponible
        #imagen.thumbnail((780, 600), Image.Resampling.LANCZOS)
        imagen = imagen.resize((780, 585), Image.Resampling.LANCZOS)

        foto = ImageTk.PhotoImage(imagen)

        self.label_video.configure(image=foto)
        self.label_video.image = foto


    def mostrar_resultado(self, total_piezas):

        if not self.panel_controles.winfo_exists():
            return

        self.master.after(
            0,
            lambda: self.resultado_id.config(
                text=f"IDENTIFICACIÓN FINALIZADA\n\n"
                    f"Total de piezas identificadas: {total_piezas}"
            )
        )



    def detener_identificacion(self):

        self.detener_id.set()

        self.estado_id.config(
            text="Finalizando identificación..."
        )

        self.boton_detener.config(state="disabled")




    def cerrar(self):

        # Detener identificación si está activa
        if hasattr(self, "detener_id"):
            self.detener_id.set()

        # Detener conteo si está activo
        if hasattr(self, "evento_detener_conteo"):
            self.evento_detener_conteo.set()

        # Cerrar procesos externos, como el de Conteo
        for proc in self.procesos.values():
            if proc.poll() is None:
                proc.terminate()

        self.master.destroy()


def main():
    root = tk.Tk()
    Menu(root)
    root.mainloop()


if __name__ == "__main__":
    main()