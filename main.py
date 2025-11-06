from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchaudio import transforms
import io
import soundfile as sf

check_audio = FastAPI()

class CheckAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((8,8))
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*8*8, 128),
            nn.ReLU(),
            nn.Linear(128, 35)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

labels = {
    0:'marvin',1:'yes',2:'happy',3:'off',4:'nine',5:'zero',6:'bed',7:'sheila',
    8:'cat',9:'go',10:'stop',11:'follow',12:'down',13:'five',14:'left',15:'up',
    16:'dog',17:'four',18:'tree',19:'right',20:'wow',21:'on',22:'learn',
    23:'bird',24:'backward',25:'house',26:'seven',27:'forward',28:'visual',
    29:'six',30:'eight',31:'no',32:'two',33:'one',34:'three'
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckAudio()
model.load_state_dict(torch.load('audio.pth', map_location=device))
model.to(device)
model.eval()

transform = transforms.MelSpectrogram(sample_rate=16000, n_mels=64)
max_len = 100

def change_audio(waveform, sample_rate):
    if sample_rate != 16000:
        waveform = transforms.Resample(orig_freq=sample_rate, new_freq=16000)(torch.tensor(waveform))
    spec = transform(waveform).squeeze(0)
    if spec.shape[1] > max_len:
        spec = spec[:, :max_len]
    if spec.shape[1] < max_len:
        spec = F.pad(spec, (0, max_len - spec.shape[1]))
    return spec

@check_audio.post('/predict/')
async def predict_audio(file: UploadFile = File(...)):
    try:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail='File not found')
        wf, sr = sf.read(io.BytesIO(data), dtype='float32')
        wf = torch.tensor(wf)
        if wf.ndim == 1:
            wf = wf.unsqueeze(0)
        spec = change_audio(wf, sr).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            y_pred = model(spec)
            pred_ind = torch.argmax(y_pred, dim=1).item()
            pred_class = labels[pred_ind]
            return {'Index': pred_ind, 'Class': pred_class}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(check_audio, host='127.0.0.1', port=8000)