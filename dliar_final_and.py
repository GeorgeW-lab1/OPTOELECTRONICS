"""DLiar integrated into detector A; final AND with SELECT. Stdlib only."""
import argparse, csv, math, random
from collections import defaultdict, deque

class DLiar:
    def __init__(self):
        self.base=defaultdict(lambda:[1,1]); self.ctx=defaultdict(lambda:[1,1]); self.err=defaultdict(lambda:[1,1])
    def predict(self,prev,state):
        m=self.base[prev]; c=self.ctx[prev,state]; n=sum(c)-2
        p0=m[1]/sum(m); w=n/(n+12); p=(1-w)*p0+w*c[1]/sum(c)
        raw=int(p>=.5); e=self.err[prev,state,raw]; k=sum(e)-2; z=k/(k+20)
        correction=e[1]/sum(e) if raw==0 else e[0]/sum(e)
        return (1-z)*p+z*correction,p0,raw
    def update(self,prev,state,raw,y):
        self.base[prev][y]+=1; self.ctx[prev,state][y]+=1; self.err[prev,state,raw][int(raw!=y)]+=1

class Circuit:
    def __init__(self,seed,window):
        self.rng=random.Random(seed); self.v=0.; self.intensity=.5; self.q=0; self.select=1; self.a=0; self.b=0
        self.delay=deque(); self.window=window; self.count=0
    def sense(self,t,x):
        self.intensity=.85*self.intensity+.15*self.rng.random()
        self.a=int(self.rng.random()<self.intensity)
        drive=5.*int((x+t//10)%2==0)
        self.v=drive+(self.v-drive)*math.exp(-.01/.05); self.b=int(self.v>.7)
    def advance(self,t):
        self.delay.append(self.a & self.b)
        if len(self.delay)<=15: return
        delayed=self.delay.popleft()
        if self.window and self.count%self.window==0: self.select=1
        self.select &= delayed; self.count+=1
        if t%10==0: self.q=delayed | (self.a | self.b)

def run(a):
    c=Circuit(a.seed,a.select_window); m=DLiar(); noise=random.Random(a.seed+1); rand=random.Random(a.seed+2)
    prev=0; wins=[0,0,0]; n=ones=enabled=finalwins=0
    with open(a.csv,'w',newline='') as f:
        out=csv.writer(f); out.writerow(['tick','detector_A','detector_B','SELECT','observe','dliar_prediction','A_DLiar','FINAL_AND','probe_truth','probe_measured','final_target','probability'])
        for t in range(2*a.steps):
            c.sense(t,(t//100)%2); c.advance(t)
            state=(c.a,c.b,c.select,c.q,t%10)
            p,pm,raw=m.predict(prev,state); pred=int(p>=.5)
            # A is physically gated by DLiar; raw A still feeds original circuit and probe.
            a_dliar=c.a & pred; final=a_dliar & c.select
            if t>=a.steps: continue # independent probe stopped; inference continues frozen
            truth=c.a & c.b; y=truth ^ int(noise.random()<a.probe_err)
            target=y & c.select
            if t>=a.warmup:
                n+=1; ones+=final; enabled+=c.select; finalwins+=int(final==target)
                for i,v in enumerate((pred,int(pm>=.5),rand.randrange(2))): wins[i]+=int(v==y)
                out.writerow([t,c.a,c.b,c.select,c.q,pred,a_dliar,final,truth,y,target,p])
                if n%a.report==0 or t==a.steps-1:
                    print(f'A={c.a} B={c.b} DLiar={pred} A_DLiar={a_dliar} SELECT={c.select} FINAL={final} probe={y} | N={n} DLiar={wins[0]/n:.2%} Markov={wins[1]/n:.2%} Random={wins[2]/n:.2%} FINAL_high={ones/n:.2%} SELECT_high={enabled/n:.2%} FINAL_agreement={finalwins/n:.2%}')
            m.update(prev,state,raw,y); prev=y
    print(f'Probe duration={a.steps*.01:.2f}s; main duration={2*a.steps*.01:.2f}s; last FINAL={final}; CSV={a.csv}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=20000); p.add_argument('--warmup',type=int,default=1000); p.add_argument('--report',type=int,default=1000)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--probe-err',type=float,default=.05); p.add_argument('--select-window',type=int,default=10,help='Reset running AND every N delayed samples; 0 = permanent latch as original diagram')
    p.add_argument('--csv',default='dliar_final_and.csv'); a=p.parse_args()
    if not (0<=a.warmup<a.steps and a.report>0 and 0<=a.probe_err<=1 and a.select_window>=0): p.error('Invalid parameters')
    run(a)
