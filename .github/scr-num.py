import sys; sys.path.insert(0,'backend')
from types import SimpleNamespace
from labs import LABS
def run(lab,method,**o):
    L=LABS[lab]; M=L.methods[method]; s={x.name:x.value if hasattr(x,'value') else list(x.options)[0] for x in (*L.settings,*M.settings)}; s['added']=[]; s.update(o)
    f=list(M.run(SimpleNamespace(**s)))[-1]; print('SAY',lab,method,o,f.scores,f.facts,flush=True)
for m in ('convolution','full','straight'):
    for p in (0,1):
        for s in (0,1,2): run('digits',m,push=p,seed=s) if 'seed' in [x.name for x in LABS['digits'].methods[m].settings] else run('digits',m,push=p)
for ground in ('fog',):
    pass
