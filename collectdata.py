# collect_data.py
# Press SPACE to record a clip, Q to quit
import cv2, os, numpy as np
from config import SIGNS, IMG_SIZE, SEQ_LEN, DATA_DIR, CLIPS_PER_SIGN

def get_mask(frame):
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m1    = cv2.inRange(hsv,   np.array([0,  15, 40]),  np.array([25, 255,255]))
    m2    = cv2.inRange(hsv,   np.array([160,15, 40]),  np.array([180,255,255]))
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    m3    = cv2.inRange(ycrcb, np.array([0,133,77]),    np.array([255,173,127]))
    mask  = cv2.bitwise_or(cv2.bitwise_or(m1,m2), m3)
    k     = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))
    mask  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask  = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    return mask

def process(frame):
    mask    = get_mask(frame)
    out     = cv2.bitwise_and(frame, frame, mask=mask)
    resized = cv2.resize(out, (IMG_SIZE, IMG_SIZE))
    return resized  # colour BGR, shape (64,64,3)

def count_clips(sign):
    d = os.path.join(DATA_DIR, sign)
    if not os.path.exists(d): return 0
    return len([x for x in os.listdir(d) if os.path.isdir(os.path.join(d,x))])

def record_clip(cap, sign, idx):
    clip_dir = os.path.join(DATA_DIR, sign, f"clip_{idx:03d}")
    os.makedirs(clip_dir, exist_ok=True)
    # countdown
    for i in range(3,0,-1):
        ret,f = cap.read()
        if not ret: return False
        f = cv2.flip(f,1)
        cv2.putText(f, str(i), (f.shape[1]//2-40, f.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 5, (0,0,255), 8)
        cv2.imshow("Collect", f)
        cv2.waitKey(600)
    # record
    saved = 0
    while saved < SEQ_LEN:
        ret,frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame,1)
        processed = process(frame)
        cv2.imwrite(os.path.join(clip_dir, f"f{saved:02d}.png"), processed)
        cv2.rectangle(frame,(0,0),(frame.shape[1],frame.shape[0]),(0,255,0),6)
        cv2.putText(frame, f"REC {saved+1}/{SEQ_LEN}", (10,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Collect", frame)
        cv2.waitKey(1)
        saved += 1
    return saved == SEQ_LEN

def main():
    for s in SIGNS:
        os.makedirs(os.path.join(DATA_DIR, s), exist_ok=True)
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        print("Cannot open webcam"); return

    for sign in SIGNS:
        idx = count_clips(sign)
        print(f"\nSign: {sign.upper()} — need {CLIPS_PER_SIGN} clips, have {idx}")
        while idx < CLIPS_PER_SIGN:
            ret,frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame,1)
            cv2.putText(frame, f"{sign.upper()}  {idx}/{CLIPS_PER_SIGN}", (10,45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,255,120), 2)
            cv2.putText(frame, "SPACE=record  N=next  Q=quit", (10,85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 1)
            cv2.imshow("Collect", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                cap.release(); cv2.destroyAllWindows(); return
            if key == ord('n'): break
            if key == ord(' '):
                if record_clip(cap, sign, idx):
                    idx += 1
                    print(f"  Saved {idx}/{CLIPS_PER_SIGN}")
        print(f"Done: {sign}")

    cap.release()
    cv2.destroyAllWindows()
    print("\nAll done! Run: python train.py")

if __name__ == "__main__":
    main()