# inference.py
# Run: python inference.py   |   Q to quit
import cv2, os, threading
import numpy as np
import torch
from config import SIGNS, IMG_SIZE, SEQ_LEN, MODEL_PATH, CONFIDENCE, SPEAK_FRAMES
from model import SignModel

try:
    import pyttsx3
    _eng = pyttsx3.init()
    _eng.setProperty('rate', 145)
    TTS = True
except Exception:
    TTS = False
    print("No voice — install pyttsx3")

_busy = False
def speak(word):
    global _busy
    if not TTS or _busy: return
    def _r():
        global _busy
        _busy = True
        try: _eng.say(word); _eng.runAndWait()
        except Exception: pass
        _busy = False
    threading.Thread(target=_r, daemon=True).start()

def get_mask(frame):
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m1    = cv2.inRange(hsv,   np.array([0,  15,40]),  np.array([25, 255,255]))
    m2    = cv2.inRange(hsv,   np.array([160,15,40]),  np.array([180,255,255]))
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    m3    = cv2.inRange(ycrcb, np.array([0,133,77]),   np.array([255,173,127]))
    mask  = cv2.bitwise_or(cv2.bitwise_or(m1,m2), m3)
    k     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    return mask

def process(frame):
    mask    = get_mask(frame)
    out     = cv2.bitwise_and(frame, frame, mask=mask)
    resized = cv2.resize(out, (IMG_SIZE, IMG_SIZE))
    arr     = resized.astype(np.float32) / 255.0       # (64,64,3)
    return arr, mask

def buf_to_tensor(buf):
    # buf: list of (H,W,3) arrays
    arr = np.stack(buf)                                # (SEQ_LEN,H,W,3)
    arr = np.transpose(arr, (3,0,1,2))                 # (3,SEQ_LEN,H,W)
    return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)  # (1,3,SEQ,H,W)

def run():
    if not os.path.exists(MODEL_PATH):
        print(f"No model found at {MODEL_PATH}. Run train.py first."); return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = SignModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()
    print(f"Model loaded on {device}")
    print("Signs:", [s.upper() for s in SIGNS])
    print("Press Q to quit\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    buf         = []
    conf_count  = 0
    last_spoken = ""
    cur_sign    = ""
    cur_conf    = 0.0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        proc, mask = process(frame)
        buf.append(proc)
        if len(buf) > SEQ_LEN:
            buf.pop(0)

        # hand box
        ctrs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hbox = None
        if ctrs:
            big = max(ctrs, key=cv2.contourArea)
            if cv2.contourArea(big) > 1500:
                hbox = cv2.boundingRect(big)

        if len(buf) == SEQ_LEN:
            with torch.no_grad():
                t      = buf_to_tensor(buf).to(device)
                probs  = torch.softmax(model(t), dim=1)[0]
                conf, idx = probs.max(0)
                cur_conf = conf.item()
                cur_sign = SIGNS[idx.item()].upper()

            if cur_conf >= CONFIDENCE:
                conf_count += 1
                if conf_count >= SPEAK_FRAMES and cur_sign != last_spoken:
                    last_spoken = cur_sign
                    speak(cur_sign)
                    print(f">>> {cur_sign}  {cur_conf*100:.0f}%")
            else:
                conf_count = 0

        # ── Draw UI ──────────────────────────────────────────────────
        disp = frame.copy()
        h, w = disp.shape[:2]

        if hbox:
            x,y,bw,bh = hbox
            cv2.rectangle(disp,(x,y),(x+bw,y+bh),(0,255,80),2)

        # dark bar at bottom
        bar = disp.copy()
        cv2.rectangle(bar,(0,h-120),(w,h),(0,0,0),-1)
        cv2.addWeighted(bar,0.6,disp,0.4,0,disp)

        # big sign text
        if cur_sign:
            font  = cv2.FONT_HERSHEY_DUPLEX
            scale = 2.5
            thick = 4
            sz    = cv2.getTextSize(cur_sign, font, scale, thick)[0]
            tx    = (w - sz[0])//2
            ty    = h - 50
            cv2.putText(disp, cur_sign, (tx+3,ty+3), font, scale,(0,0,0),  thick+2)
            col = (0,255,80) if conf_count >= SPEAK_FRAMES else (0,220,255)
            cv2.putText(disp, cur_sign, (tx,ty),     font, scale, col,     thick)

        # confidence bar
        bw2 = int((w-40)*cur_conf)
        bc  = (0,255,80) if cur_conf >= CONFIDENCE else (0,165,255)
        cv2.rectangle(disp,(20,h-20),(w-20,h-8),(60,60,60),-1)
        cv2.rectangle(disp,(20,h-20),(20+bw2,h-8),bc,-1)
        cv2.putText(disp,f"{cur_conf*100:.0f}%",(w-55,h-9),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)

        cv2.putText(disp,f"buf {len(buf)}/{SEQ_LEN} | Q=quit",(10,25),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(160,160,160),1)

        cv2.imshow("Sign Language Live", disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run()