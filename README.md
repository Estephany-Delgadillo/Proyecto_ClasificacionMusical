# Clasificación automática de géneros musicales
Proyecto final — Redes Neuronales y Aprendizaje Profundo, UPIIT-IPN.

## Contenido
- Notebook.ipynb: notebook original ejecutado, versión CPU.
- modelos/: seis checkpoints CNN completos, tres modelos de regresión logística, normalización y protocolo.
- resultados/: tablas experimentales y particiones.
- graficas/: figuras originales.
- demo.py: inferencia independiente con el modelo seleccionado en validación.
- requirements.txt: versiones registradas en Colab durante el experimento.

## Reproducir el experimento
Abrir Notebook.ipynb en Google Colab, seleccionar CPU (GPU opcional), autorizar Google Drive y ejecutar las celdas en orden. El notebook incluye la descarga y verificación SHA-1 de FMA-small y sus metadatos. Los audios y características no se redistribuyen. Para una reproducción desde cero utilizar una carpeta de respaldo nueva en la configuración del notebook (BACKUP), sin sobrescribir el respaldo original. No modificar el protocolo usando las métricas de prueba.

Fuente de datos: https://github.com/mdeff/fma

## Demostración local sin entrenamiento
Extraer el ZIP. Desde su carpeta raíz, en un entorno Python con PyTorch CPU, librosa, numpy, soundfile y Gradio instalados, ejecutar:
```
python demo.py
```
O bien `python demo.py "ruta/al/audio.mp3"` para obtener puntuaciones en la terminal.
Usar archivos propios o autorizados. El modelo siempre elige entre ocho clases y las puntuaciones no están calibradas.

## Dependencias
requirements.txt conserva exactamente las versiones reportadas por el entorno original. La variante +cpu de PyTorch puede requerir su índice oficial de ruedas CPU (https://pytorch.org/get-started/locally/). No se ha comprobado que todas las versiones estén disponibles en todos los sistemas operativos. El notebook instala sus bibliotecas en Colab y registra las versiones efectivamente utilizadas.

## Resultados de referencia
F1 macro en prueba: regresión logística 0.316812; CNN con Dropout 0.407486; CNN sin Dropout 0.412439. Tres semillas: 42, 123, 2026. Mejora propuesta: 9.0674 puntos porcentuales.
Se comprobaron los seis checkpoints CNN mediante carga segura de pesos e inferencia sobre un tensor sintético. No se ha repetido el entrenamiento completo en un entorno limpio ni verificado aquí la inferencia de audio real de demo.py o la carga de los modelos joblib. Las métricas son las guardadas de la ejecución original.
