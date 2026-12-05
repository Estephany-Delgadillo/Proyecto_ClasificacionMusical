"""Inferencia CPU con los pesos entregados; no requiere entrenar."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
MODELOS = ROOT / "modelos"
GENEROS = ["Electronic","Experimental","Folk","Hip-Hop","Instrumental","International","Pop","Rock"]
torch.set_num_threads(2)

class CNNMusical(nn.Module):
    def __init__(self,dropout=.3):
        super().__init__()
        self.caracteristicas=nn.Sequential(
            nn.Conv2d(1,8,3,stride=2,padding=1),nn.BatchNorm2d(8),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(8,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.AdaptiveAvgPool2d((4,4)))
        self.clasificador=nn.Sequential(nn.Flatten(),nn.Linear(512,64),nn.ReLU(),nn.Dropout(dropout),nn.Linear(64,8))
    def forward(self,x): return self.clasificador(self.caracteristicas(x))


def cargar_modelo():
    protocolo = json.loads((MODELOS / "protocolo.json").read_text(encoding="utf-8"))
    ck = torch.load(MODELOS / protocolo["demo"], map_location="cpu", weights_only=True)
    modelo = CNNMusical(ck["cfg"][2])
    modelo.load_state_dict(ck["mejor_estado"])
    return modelo.eval()

def clasificar(ruta):
    import librosa
    audio, _ = librosa.load(ruta, sr=22050, mono=True, duration=30)
    if not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-8:
        raise ValueError("Audio vacio, invalido o sin señal")
    audio = librosa.util.fix_length(audio, size=661500).astype(np.float32)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=audio,sr=22050,n_fft=2048,hop_length=1024,n_mels=64,power=2),ref=1.0,top_db=80).astype(np.float32)
    with np.load(MODELOS / "normalizacion.npz", allow_pickle=False) as datos:
        a = (mel-datos["media"][:,None])/datos["desviacion"][:,None]
    t = (a.shape[1]//4)*4
    x = a[:,:t].reshape(64,-1,4).mean(axis=2,dtype=np.float32)[None,None]
    with torch.inference_mode():
        p = torch.softmax(cargar_modelo()(torch.from_numpy(x)),dim=1)[0].numpy()
    return dict(zip(GENEROS,map(float,p)))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?")
    args = parser.parse_args()
    if args.audio:
        print(json.dumps(clasificar(args.audio),indent=2))
    else:
        import gradio as gr
        gr.Interface(fn=clasificar, inputs=gr.Audio(type="filepath",label="Archivo musical"), outputs=gr.Label(num_top_classes=8), title="Clasificador de generos musicales", description="Hasta 30 segundos; ocho clases; puntuaciones no calibradas.").launch()
