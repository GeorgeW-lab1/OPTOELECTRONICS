import argparse
import sys
import secrets
import time
import csv
import itertools
from collections import deque
import numpy as np

NAMES = ('arrival_time', 'wavelength', 'polarisation', 'intensity')


def simulate(rng, count, limit, noise, independent=False):
    n = rng.integers(1, limit + 1, count)
    source = rng.integers(1, limit + 1, count) if independent else n
    # Synthetic, calibrated detector units, not a photon dynamics simulation.
    x = np.column_stack((source % 31, source % 37,
                         source % 17, source % 23)).astype(float)
    x += rng.normal(0, noise, x.shape)
    return n, x


def load_csv(path, limit):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    n = np.array([int(r['number']) for r in rows])
    x = np.array([[float(r[k]) for k in NAMES] for r in rows])
    if not len(n) or np.any((n < 1) | (n > limit)) or not np.isfinite(x).all():
        raise ValueError('Invalid number or detector measurement')
    return n, x


class DPPCM:
    def __init__(self, limit, window, threshold, confidence):
        self.limit = limit
        self.window = window
        self.threshold = threshold
        self.confidence = confidence
        self.history = deque(maxlen=window)
        self.locked = False

    def fit(self, n, x):
        # Learn signatures from labelled calibration events only.
        counts = np.bincount(n, minlength=self.limit + 1)[1:]
        if np.any(counts < 2):
            raise ValueError('Calibration needs at least two examples of every number; increase --train')
        self.means = np.stack([np.bincount(n, weights=x[:, j], minlength=self.limit + 1)[1:] / counts for j in range(x.shape[1])], axis=1)
        residual = x - self.means[n - 1]
        self.sigma = np.maximum(np.sqrt(np.sum(residual**2, axis=0) / (len(n) - self.limit)), 1e-6)

    def decode(self, row, pair):
        idx = list(pair)
        z = (self.means[:, idx] - row[idx]) / self.sigma[idx]
        logits = -0.5 * np.sum(z*z, axis=1)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        k = int(p.argmax())
        return k + 1, float(p[k]), p

    def discover(self, n, x):
        best = (-1, -1.0)
        for pair in itertools.combinations(range(x.shape[1]), 2):
            correct = 0
            loss = 0.0
            for actual, row in zip(n, x):
                pred, _, p = self.decode(row, pair)
                correct += pred == actual
                loss -= np.log(max(p[actual-1], 1e-300))
            score = (correct / len(n), -loss / len(n))
            print(f'PAIR {NAMES[pair[0]]:14s} + {NAMES[pair[1]]:14s} accuracy={score[0]:8.3%} logloss={-score[1]:.4f}')
            if score > best:
                best, self.pair = score, pair
        print('SELECTED:', *(NAMES[j] for j in self.pair))

    def predict(self, row):
        pred, conf, p = self.decode(row, self.pair)
        # Posterior expected values of the unobserved channels.
        remaining = {NAMES[j]: float(p @ self.means[:, j]) for j in range(len(NAMES)) if j not in self.pair}
        accepted = self.locked and conf >= self.confidence
        return pred, conf, accepted, remaining

    def observe(self, actual, row, pred, conf):
        a, b = self.pair
        z = np.abs((row - self.means[actual-1]) / self.sigma)
        self.history.append((z[a] <= 3, z[b] <= 3, pred == actual, pred == actual and conf >= self.confidence))
        scores = np.mean(self.history, axis=0)
        self.locked = len(self.history) == self.window and min(scores) >= self.threshold
        return scores


class OptimisedDPPCM(DPPCM):
    """Batch Gaussian validation, with the exact original scoring and lock."""
    def discover(self,n,x):
        best=(-1,-1.0)
        for pair in itertools.combinations(range(x.shape[1]),2):
            correct=0
            loss=0.0
            idx=list(pair)
            # Chunking bounds memory, even for large candidate ranges.
            batch=max(1,min(128,2000000//self.limit))
            for start in range(0,len(n),batch):
                actual=n[start:start+batch]
                z=(self.means[None,:,idx]-x[start:start+batch,None,idx])/self.sigma[idx]
                logits=-0.5*np.sum(z*z,axis=2)
                p=np.exp(logits-logits.max(axis=1,keepdims=True))
                p/=p.sum(axis=1,keepdims=True)
                correct+=int(np.sum(p.argmax(axis=1)+1==actual))
                # Maintain the original accumulation order and pair tie-break.
                for value in p[np.arange(len(actual)),actual-1]:
                    loss-=np.log(max(value,1e-300))
            score=(correct/len(n),-loss/len(n))
            print(f'PAIR {NAMES[pair[0]]:14s} + {NAMES[pair[1]]:14s} accuracy={score[0]:8.3%} logloss={-score[1]:.4f}')
            if score>best:
                best,self.pair=score,pair
        print('SELECTED:',*(NAMES[j] for j in self.pair))


def run(args, rng, independent=False, data=None):
    print('\n===', 'CSV DATA' if data is not None else ('INDEPENDENT CONTROL' if independent else 'CORRELATED PHYSICAL SIMULATION'), '===')
    if data is None:
        # Balanced calibration ensures all candidate numbers are represented.
        if args.train < 2 * args.limit:
            raise ValueError('--train must be at least twice --limit')
        n = np.resize(np.arange(1, args.limit+1), args.train)
        rng.shuffle(n)
        source = rng.integers(1, args.limit+1, len(n)) if independent else n
        x = np.column_stack([source % k for k in (31,37,17,23)]).astype(float)
        x += rng.normal(0, args.noise, x.shape)
        nv, xv = simulate(rng, args.validation, args.limit, args.noise, independent)
        nt, xt = simulate(rng, args.events, args.limit, args.noise, independent)
    else:
        n_all, x_all = data
        a, b = args.train, args.train + args.validation
        if len(n_all) <= b:
            raise ValueError('CSV must contain calibration, validation and test rows')
        n, x = n_all[:a], x_all[:a]
        nv, xv = n_all[a:b], x_all[a:b]
        nt, xt = n_all[b:], x_all[b:]
    model = OptimisedDPPCM(args.limit, args.window, args.threshold, args.confidence)
    model.fit(n, x)
    model.discover(nv, xv)
    correct = accepted = accepted_correct = baseline = 0
    squared = np.zeros(len(NAMES))
    locks = unlocks = 0
    for i, (actual, row) in enumerate(zip(nt, xt), 1):
        pred, conf, use, remaining = model.predict(row)
        correct += pred == actual
        accepted += use
        accepted_correct += use and pred == actual
        baseline += rng.integers(1, args.limit+1) == actual
        for name, value in remaining.items():
            j = NAMES.index(name)
            squared[j] += (value-row[j])**2
        old = model.locked
        scores = model.observe(actual, row, pred, conf)
        locks += not old and model.locked
        unlocks += old and not model.locked
        if i % args.display == 0 or old != model.locked or i == len(nt):
            print(f'Event={i:06d} | Actual={actual:04d} | Candidate={pred:04d} | Confidence={conf:8.3%} | PA={scores[0]:7.2%} | PB={scores[1]:7.2%} | Joint={scores[2]:7.2%} | Lock={model.locked} | Output={pred if use else "ABSTAIN"}')
    print(f'Events={len(nt)} | Forced accuracy={correct/len(nt):.4%} | Random baseline observed={baseline/len(nt):.4%} | Uniform theoretical={1/args.limit:.4%}')
    print(f'Accepted={accepted} | Coverage={accepted/len(nt):.2%} | Locks={locks} | Unlocks={unlocks}')
    print('Accepted accuracy:', f'{accepted_correct/accepted:.4%}' if accepted else 'undefined (abstained)')
    for j in range(len(NAMES)):
        if j not in model.pair:
            print(f'Unobserved {NAMES[j]} RMSE={np.sqrt(squared[j]/len(nt)):.4f}')


def optical_features(frame):
    h, w = frame.shape[:2]
    if min(h,w)<9:
        raise ValueError("Camera frame too small")
    # Use top third only for color.
    bgr = frame[:h//3,:,:3].mean(axis=(0,1))
    # Representative RGB band centers, not calibrated physical wavelengths.
    wavelength = float(bgr @ [460.,540.,610.] / bgr.sum()) if bgr.sum()>3 else None
    center=frame[h//3:2*h//3,w//3:2*w//3,:3].mean(axis=(0,1))
    intensity=float(center @ [0.114,0.587,0.299])
    return wavelength,intensity


class Camera:
    def __init__(self,a):
        try:
            import cv2
        except ImportError:
            raise RuntimeError("Install with: py -m pip install numpy opencv-python")
        self.cv=cv2
        self.a=a
        backend={"auto":cv2.CAP_ANY,"dshow":cv2.CAP_DSHOW,"msmf":cv2.CAP_MSMF}[a.backend]
        self.cap=cv2.VideoCapture(a.camera,backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("Cannot open USB camera. Try --camera 1 or --backend dshow.")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
        self.prev=None
        self.next_sample=0.
    def sample(self):
        misses=0
        while True:
            ok,frame=self.cap.read()
            now=time.monotonic()
            if not ok:
                misses+=1
                if misses>=30:
                    raise RuntimeError("Camera disconnected or unreadable.")
                time.sleep(.03)
                continue
            misses=0
            dt=None if self.prev is None else (now-self.prev)*1000
            self.prev=now
            if not self.a.no_preview:
                h,w=frame.shape[:2]
                preview=frame.copy()
                self.cv.rectangle(preview,(0,0),(w-1,h//3-1),(0,255,0),2)
                self.cv.putText(preview,"Arrival + RGB proxy | Q to quit",(8,24),self.cv.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                self.cv.imshow("Single pair DPPCM",preview)
                if (self.cv.waitKey(1)&255) in (ord("q"),27):
                    raise KeyboardInterrupt
            if dt is not None and now>=self.next_sample:
                self.next_sample=now+self.a.interval
                wave,intensity=optical_features(frame)
                # Unusable dark frames are not falsely assigned a color.
                if wave is not None:
                    return dt,wave,intensity
    def close(self):
        self.cap.release()
        if not self.a.no_preview:
            self.cv.destroyAllWindows()



class OpticalCamera:
    """Screen-to-webcam optical link. The detector never reads scheduled
    pulse times or digital RGB settings as features: it measures camera pixels
    and host arrival times of two detected optical rising edges."""
    def __init__(self,a):
        self.a=a
        self.camera=None
        try:
            import cv2
        except ImportError:
            raise RuntimeError("Install: py -m pip install numpy opencv-python")
        self.cv=cv2
        self.name="DPPCM OPTICAL ENCODER"
        self.cap=cv2.VideoCapture(a.camera if a.camera is not None else 0,
             {"auto":cv2.CAP_ANY,"dshow":cv2.CAP_DSHOW,"msmf":cv2.CAP_MSMF}[a.backend])
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("USB camera unavailable")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,a.height)
        try:
            cv2.namedWindow(self.name,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.name,780,320)
            cv2.moveWindow(self.name,300,20)
            self.present(True,18,12)
            print("Aim camera at encoder window. Select timing WHITE patch, then COLOUR patch, then GRAY patch.")
            frame=self.frames_for(1.0)
            self.rois=[]
            for title in ("Timing white patch","Colour patch","Intensity gray patch"):
                rect=tuple(map(int,cv2.selectROI(title,frame,showCrosshair=True,fromCenter=False)))
                cv2.destroyWindow(title)
                if rect[2]<3 or rect[3]<3:
                    raise RuntimeError("ROI selection cancelled or too small")
                self.rois.append(rect)
            for i,r in enumerate(self.rois):
                for q in self.rois[:i]:
                    if max(r[0],q[0])<min(r[0]+r[2],q[0]+q[2]) and max(r[1],q[1])<min(r[1]+r[3],q[1]+q[3]):
                        raise RuntimeError("ROIs must not overlap")
            # Detector threshold measured from real dark and bright images,
            # separate from the original DPPCM labelled calibration.
            self.present(False,18,12)
            dark=self.frames_for(.6)
            lo=self.level(dark,0)
            self.present(True,18,12)
            bright=self.frames_for(.6)
            hi=self.level(bright,0)
            if hi-lo<20:
                raise RuntimeError("Timing marker contrast too low; check camera alignment")
            self.threshold=(lo+hi)/2
            print(f"Measured timing marker threshold: {self.threshold:.1f}")
        except BaseException:
            self.close()
            raise

    def present(self,on,b,c):
        image=np.zeros((320,780,3),dtype=np.uint8)
        image[:]=(35,35,35)
        image[35:285,20:250]=255 if on else 0
        # 37 screen colour levels; RGB proxy, not monochromatic wavelength.
        q=b/36
        image[35:285,275:505]=(round(240*(1-q)+10),40,round(10+240*q))
        image[35:285,530:760]=round(35+185*c/22)
        self.cv.imshow(self.name,image)
        self.key()

    def key(self):
        if (self.cv.waitKey(1)&255) in (ord("q"),27):
            raise KeyboardInterrupt

    def read(self):
        ok,frame=self.cap.read()
        t=time.monotonic()
        if not ok:
            raise RuntimeError("Camera frame unavailable")
        self.key()
        return t,frame

    def frames_for(self,duration):
        end=time.monotonic()+duration
        frame=None
        while frame is None or time.monotonic()<end:
            _,frame=self.read()
        return frame

    def roi_mean(self,frame,i):
        x,y,w,h=self.rois[i]
        return frame[y:y+h,x:x+w,:3].mean(axis=(0,1))

    def level(self,frame,i):
        return float(self.roi_mean(frame,i) @ [0.114,.587,.299])

    def sample_number(self,n):
        # The source value is used only for controlling the screen.
        a,b,c=n%31,n%37,n%23
        period=(self.a.pulse_base_ms+self.a.pulse_step_ms*a)/1000
        self.present(False,b,c)
        self.frames_for(.30)
        self.present(True,b,c)
        start=time.monotonic()
        state=True
        second=False
        rising=[]
        was_high=False
        colors=[]
        intensities=[]
        while time.monotonic()-start<period+1.0:
            now=time.monotonic()
            if state and not second and now-start>=.13:
                self.present(False,b,c)
                state=False
            if not second and now-start>=period:
                self.present(True,b,c)
                second=True
            t,frame=self.read()
            high=self.level(frame,0)>=self.threshold
            if high and not was_high:
                rising.append(t)
            was_high=high
            if t-start>.20:
                color=self.roi_mean(frame,1)
                if color.sum()>3:
                    colors.append(float(color@[460.,540.,610.]/color.sum()))
                    intensities.append(self.level(frame,2))
            if second and len(rising)>=2 and colors:
                # Only two measured optical edges determine the timing value.
                return ((rising[1]-rising[0])*1000,
                        float(np.mean(colors)),float(np.mean(intensities)))
        raise RuntimeError("Two optical edges not detected. Increase --pulse-base-ms / --pulse-step-ms or improve marker contrast.")

    def close(self):
        self.cap.release()
        self.cv.destroyAllWindows()


class MockOptical:
    """Synthetic positive/negative optical link test; explicitly not hardware."""
    def __init__(self,a):
        self.a=a
        self.rng=np.random.default_rng(a.seed)
    def sample_number(self,n):
        return (self.a.pulse_base_ms+self.a.pulse_step_ms*(n%31)+self.rng.normal(0,5),
                460+150*(n%37)/36+self.rng.normal(0,.15),
                35+185*(n%23)/22+self.rng.normal(0,.2))
    def close(self):
        pass


class MockCamera:
    """Software test for camera acquisition path; not actual camera data."""
    def __init__(self,args):
        self.rng=np.random.default_rng(args.seed)
    def sample(self):
        return (float(self.rng.uniform(25,100)),
                float(536.67+self.rng.normal(0,.1)),
                float(self.rng.uniform(10,240)))
    def close(self):
        pass


def run_camera(args,rng):
    """Separate hardware input path. The original DPPCM class is untouched."""
    global NAMES
    if args.train < 2*args.limit:
        raise ValueError('--train must be at least twice --limit for the original fit()')
    original_names=NAMES
    # Real cameras have no polarisation detector. Centre intensity is retained
    # as a held-out measurement for the original RMSE check.
    NAMES=('arrival_time','wavelength','intensity')
    source=None
    try:
        optical=args.optical or args.mock_optical
        source=(MockOptical(args) if args.mock_optical else OpticalCamera(args)) if optical else (MockCamera(args) if args.mock_camera else Camera(args))
        print(('MOCK OPTICAL LINK' if args.mock_optical else 'LIVE OPTICAL LINK') if optical else
              ('MOCK CAMERA TEST' if args.mock_camera else 'LIVE USB CAMERA'))
        print('Only arrival_time + wavelength selected for prediction. Intensity held out for RMSE.')
        print(('Detected optical pulse interval' if optical else 'Frame interval')+' and RGB proxy, not single photon timing/spectroscopy. No polarisation measurement.')
        print('Targets are deliberately optically encoded.' if optical and not args.optical_independent else
              'Targets are independent of the measurements.')
        print('Original fit() requires labelled calibration.')
        n=np.resize(np.arange(1,args.limit+1),args.train)
        rng.shuffle(n)
        def capture(count,phase,labels=None):
            rows=[]
            for i in range(count):
                if optical:
                    code=int(labels[i]) if not args.optical_independent else int(rng.integers(1,args.limit+1))
                    rows.append(source.sample_number(code))
                else:
                    rows.append(source.sample())
                if (i+1)%args.display==0 or i+1==count:
                    print(f'{phase}: {i+1}/{count}',flush=True)
            return np.asarray(rows,dtype=float)
        x=capture(args.train,'Calibration',n)
        nv=np.array([secrets.randbelow(args.limit)+1 for _ in range(args.validation)])
        xv=capture(args.validation,'Validation',nv)
        model=OptimisedDPPCM(args.limit,args.window,args.threshold,args.confidence)
        model.fit(n,x)
        # Use the unchanged discover() with the requested two input columns.
        # Means still include measured intensity for predict() to reconstruct.
        model.discover(nv,xv[:,:2])
        correct=accepted=accepted_correct=baseline=locks=unlocks=0
        squared=np.zeros(len(NAMES))
        loss=0.0
        total=0
        print('TEST: model predicts from detector measurements; independent targets are drawn after prediction.')
        try:
            for i in range(1,args.events+1):
                if optical and not args.optical_independent:
                    encoded=secrets.randbelow(args.limit)+1
                    row=np.array(source.sample_number(encoded))
                elif optical:
                    encoded=None
                    row=np.array(source.sample_number(secrets.randbelow(args.limit)+1))
                else:
                    encoded=None
                    row=np.array(source.sample())
                pred,conf,use,remaining=model.predict(row)
                _,_,p=model.decode(row,model.pair)
                actual=encoded if encoded is not None else secrets.randbelow(args.limit)+1
                total+=1
                correct+=pred==actual
                accepted+=use
                accepted_correct+=use and pred==actual
                baseline+=secrets.randbelow(args.limit)+1==actual
                loss-=np.log(max(p[actual-1],1e-300))
                for name,value in remaining.items():
                    j=NAMES.index(name)
                    squared[j]+=(value-row[j])**2
                old=model.locked
                scores=model.observe(actual,row,pred,conf)
                locks+=not old and model.locked
                unlocks+=old and not model.locked
                if i==1 or i%args.display==0 or old!=model.locked or i==args.events:
                    print(f'Event={i:06d} | arrival={row[0]:.3f}ms | wavelength_proxy={row[1]:.3f}nm | '
                          f'Actual={actual:04d} | Candidate={pred:04d} | Confidence={conf:8.3%} | '
                          f'PA={scores[0]:7.2%} | PB={scores[1]:7.2%} | Joint={scores[2]:7.2%} | '
                          f'Lock={model.locked} | Output={pred if use else "ABSTAIN"} | '
                          f'actual_intensity={row[2]:.3f} | predicted_intensity={remaining["intensity"]:.3f}',flush=True)
        except KeyboardInterrupt:
            print('Test stopped.')
        if total:
            print(f'PAIR arrival_time + wavelength accuracy={correct/total:.6%} logloss={loss/total:.6f}')
            print(f'Events={total} | Forced accuracy={correct/total:.4%} | Random baseline observed={baseline/total:.4%} | Uniform theoretical={1/args.limit:.4%}')
            print(f'Accepted={accepted} | Coverage={accepted/total:.2%} | Locks={locks} | Unlocks={unlocks}')
            print('Accepted accuracy:',f'{accepted_correct/accepted:.4%}' if accepted else 'undefined (abstained)')
            for j in range(len(NAMES)):
                if j not in model.pair:
                    print(f'Unobserved {NAMES[j]} RMSE={np.sqrt(squared[j]/total):.4f}')
    finally:
        if source:
            source.close()
        NAMES=original_names


def main():
    p = argparse.ArgumentParser(description='Non-Markovian dual persistent physical correlation model')
    p.add_argument('--limit', type=int, default=10)
    p.add_argument('--train', type=int, default=20)
    p.add_argument('--validation', type=int, default=200)
    p.add_argument('--events', type=int, default=500)
    p.add_argument('--noise', type=float, default=0.12)
    p.add_argument('--window', type=int, default=200)
    p.add_argument('--threshold', type=float, default=0.98)
    p.add_argument('--confidence', type=float, default=0.95)
    p.add_argument('--display', type=int, default=500)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--csv')
    p.add_argument('--camera',type=int,nargs='?',const=0,help='Use USB camera (index defaults to 0)')
    p.add_argument('--mock-camera',action='store_true',help='Test camera input path without hardware')
    p.add_argument('--demo',action='store_true',help='Short simulation and mock-camera demo; with --camera, short live USB demo')
    p.add_argument('--backend',choices=['auto','dshow','msmf'],default='auto')
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--interval',type=float,default=.1)
    p.add_argument('--no-preview',action='store_true')
    p.add_argument('--optical',action='store_true',help='Real screen-to-camera optical encoding with two pulse edges')
    p.add_argument('--mock-optical',action='store_true',help='Synthetic optical encoding for software test')
    p.add_argument('--optical-independent',action='store_true',help='Encode unrelated source number for random control')
    p.add_argument('--pulse-base-ms',type=float,default=300)
    p.add_argument('--pulse-step-ms',type=float,default=100)
    # Demo defaults only; explicitly supplied CLI options always take priority.
    if '--demo' in sys.argv[1:]:
        live=any(v in ('--camera','--optical') or v.startswith('--camera=') for v in sys.argv[1:])
        if live:
            p.set_defaults(limit=20,train=80,validation=40,events=100,
                           window=25,display=10,interval=.03)
        else:
            p.set_defaults(limit=1000,train=4000,validation=500,events=500,
                           window=50,display=100)
    # Practical optical hardware defaults; explicit CLI flags still override.
    if '--optical' in sys.argv[1:] and '--demo' not in sys.argv[1:]:
        p.set_defaults(limit=50,train=100,validation=30,events=60,window=20,display=5)
    a = p.parse_args()
    if min(a.limit,a.train,a.validation,a.events,a.window,a.display) < 1 or a.noise <= 0 or not 0 < a.threshold <= 1 or not 0 < a.confidence <= 1:
        p.error('Invalid model parameters')
    rng = np.random.default_rng(a.seed)
    if a.demo and a.csv:
        p.error('--demo cannot be combined with --csv')
    if a.demo:
        print('=== SHORT DEMO MODE ===')
        print(f'Numbers: 1..{a.limit} | Calibration: {a.train} | Validation: {a.validation} | Test: {a.events}')
    if a.optical or a.mock_optical:
        if a.limit>1147 or not np.isfinite([a.pulse_base_ms,a.pulse_step_ms]).all() or a.pulse_base_ms<280 or a.pulse_step_ms<=0:
            p.error('Optical encoding needs limit <= 1147, base >= 280 ms and positive step')
        if a.optical and (a.mock_optical or a.mock_camera):
            p.error('Choose real or mock optical link, not both')
    elif a.optical_independent:
        p.error('--optical-independent requires --optical or --mock-optical')
    if a.camera is not None or a.mock_camera or a.optical or a.mock_optical:
        if a.csv or min(a.width,a.height)<9 or not np.isfinite(a.interval) or a.interval<0:
            p.error('Invalid camera options')
        try:
            run_camera(a,rng)
        except KeyboardInterrupt:
            print('Stopped.')
        except (RuntimeError,ValueError,OSError) as e:
            p.error(str(e))
    elif a.csv:
        run(a, rng, data=load_csv(a.csv,a.limit))
    else:
        run(a,rng)
        run(a,rng,independent=True)
        if a.demo:
            print('\n=== DEMO: USB CAMERA INPUT PATH (MOCK) ===')
            a.mock_camera=True
            run_camera(a,rng)

if __name__ == '__main__':
    main()
