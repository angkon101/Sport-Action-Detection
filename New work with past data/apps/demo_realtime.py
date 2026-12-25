"""Live webcam / video-file demo.

A capture thread keeps a rolling buffer of the last ~2 s of frames; a worker
thread classifies the newest 16-frame window whenever it is free, so the
display never blocks on the (slow) detectors. Honest note: on a GTX 1650 the
four-stream feature extraction takes ~4 s per window, so labels refresh every
few seconds while video renders at camera rate.

    python apps/demo_realtime.py --camera 0
    python apps/demo_realtime.py --video clip.mp4
"""

import argparse
import collections
import threading
import time

import cv2

from _common import load_recognizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()
    rec = load_recognizer()
    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    buf = collections.deque(maxlen=48)
    state = {"label": "warming up...", "conf": 0.0, "busy": False, "stop": False, "latency": 0.0}

    def worker():
        while not state["stop"]:
            if len(buf) >= 16 and not state["busy"]:
                state["busy"] = True
                frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in list(buf)]
                t = time.time()
                r = rec.predict_frames(frames)
                state.update(label=r["top"][0][0], conf=r["top"][0][1], latency=time.time() - t, busy=False)
            time.sleep(0.05)

    threading.Thread(target=worker, daemon=True).start()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        buf.append(frame)
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 28), (25, 25, 25), -1)
        cv2.putText(frame, f"{state['label']}  {100 * state['conf']:.0f}%   (update {state['latency']:.1f}s)",
                    (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow("CMAT-HOI live (q to quit)", frame)
        if cv2.waitKey(1 if not args.video else 33) & 0xFF == ord("q"):
            break
    state["stop"] = True
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
