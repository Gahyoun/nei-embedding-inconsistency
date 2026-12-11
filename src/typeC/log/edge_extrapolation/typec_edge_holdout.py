"""Continue extended boundary folds and preserve the previous fit as a holdout predictor."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

import numpy as np

from typec_wide_scaling_analysis import compare_models, fit, series, unit_limit_model, verify_folds
from typec_wide_strip import Grid, mode_fraction, seeds, solve_fold, transfer


def baseline_predictions(baseline, width, length, minimum=65, threshold=.3):
    ell = length - 1
    points = [(L,q) for L,q in series(baseline,width,'edge',threshold) if L>=minimum]
    predictions = {}
    for name,power in [('inverse',1.),('square_root',.5)]:
        model = fit(points,power=power)
        predictions[name] = float(model['coefficients'][0]+model['coefficients'][1]*ell**(-power))
    common = compare_models(baseline,'edge',minimum,threshold,.5)['shared']['intercepts'][0]
    x,y = np.array(points).T
    z = 1/np.sqrt(x-1)
    a = z @ (y-common)/(z@z)
    predictions['common_square_root'] = float(common+a/np.sqrt(ell))
    b = unit_limit_model(baseline,minimum,threshold)['coefficients']
    predictions['unit_limit'] = float(1+b[width-4]/np.sqrt(ell)+b[width-1]/ell)
    return predictions


def geometry(source, x, mode, width, length):
    old, W, L = source
    y = transfer(np.asarray(old['positions']).reshape(W,L,2),width,length,'edge',(length-1)/(L-1))
    v = transfer(np.asarray(old['mode']).reshape(W,L,2),width,length,'edge',1.)
    x, y = x-x.mean(axis=1,keepdims=True), y-y.mean(axis=1,keepdims=True)
    out = []
    for reverse in (False,True):
        shift = np.arange(width*length).reshape(width,length)
        ids = (shift[:,::-1] if reverse else shift).ravel()
        u,_,v2 = np.linalg.svd(x[:,ids]@y.T)
        R = u@v2
        dist = np.linalg.norm(x[:,ids]-R@y)/np.linalg.norm(x)
        cos = abs(np.sum(mode[:,ids]*(R@v)))/np.linalg.norm(v)
        out.append((dist,cos))
    return min(out,key=lambda a:a[0])


def next_fold(width, length, carriers, estimates):
    grid = Grid(width,length,'edge')
    candidates = []
    for r in sorted(carriers,key=lambda r:(r['width']!=width,abs(np.log(r['length']/length)),abs(r['width']-width))):
        fs = [f for f in r['folds'] if mode_fraction(r,f)>=.3]
        if not fs:
            continue
        f = fs[0]
        seed = dict(r,folds=[f])
        X, mode, _, cause = next(seeds(width,length,'edge',[seed]))
        X -= X.mean(axis=1,keepdims=True)
        # Start slightly below the predicted turning point if direct transfer stalls.
        candidates.append((X,mode,cause,(f,r['width'],r['length'])))
    tried = []
    guesses = [estimates['square_root'],estimates['unit_limit'],estimates['inverse']]
    check_queue = []
    for index, candidate in enumerate(candidates[:4]):
        check_queue.append((candidate, guesses[0], False))
        if index<2:
            check_queue.append((candidate, guesses[1], False))
    for candidate in candidates[:3]:
        check_queue.append((candidate, guesses[0]-.009, True))
    for (X,mode,cause,origin), q_init,warm in check_queue:
        w = float(q_init*grid.hop)
        tried.append([cause, w, warm])
        if warm:
            X,_,grad = grid.minimize(X + .08*mode,w)
            if grad>max(.004,grid.n*1e-5):
                continue
        f = solve_fold(grid,X,w,mode,limit=17)
        if f is None or f['stable_side']!=-1:
            continue
        new = dict(width=width,length=length,placement='edge',n=grid.n,ell=grid.hop,folds=[f])
        participation = mode_fraction(new,f)
        if participation<.3:
            continue
        x,v = np.asarray(f['positions']).T,np.asarray(f['mode']).T
        shape, overlap = geometry(origin,x,v,width,length)
        if origin[1]==width and (shape>.06 or overlap<.45):
            continue
        d = grid.targets(f['w'])
        f.update(source=cause,start_w=w,method='warm transfer' if warm else 'direct transfer',
                 previous_shape_error=shape,previous_mode_overlap=overlap,mode_fraction=participation,
                 affected_pairs=int(np.count_nonzero(grid.d-d)),total_pairs=len(d))
        new.update(attempts=len(tried),tried=tried,predictions=estimates)
        return new
    return dict(width=width,length=length,placement='edge',n=grid.n,ell=grid.hop,folds=[],attempts=len(tried),
                tried=tried,predictions=estimates)


def run_width(baseline, additional, width, lengths, out):
    carriers = [r for r in [*baseline,*additional]
                if r['width'] in (4,5,6) and r['placement']=='edge' and r['folds']]
    with out.open('w',encoding='utf8') as stream:
        for length in lengths:
            r = next_fold(width,length,carriers,baseline_predictions(baseline,width,length))
            if r['folds']:
                checked = verify_folds([r]); r['verification'] = checked
                carriers.append(r)
            stream.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()
            print(width,length,[(round(f['q'],8),round(f['previous_mode_overlap'],3)) for f in r['folds']],flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('baseline',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--schedule',nargs='+',required=True)
    p.add_argument('--carriers',type=Path,nargs='*',default=[])
    p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    baseline=json.loads(a.baseline.read_text(encoding='utf8'))['cases']
    additional=[json.loads(line) for path in a.carriers for line in path.read_text(encoding='utf8').splitlines()]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[]
        for spec in a.schedule:
            w,*lengths = (int(x) for x in spec.split(','))
            jobs.append(pool.submit(run_width,baseline,additional,w,lengths,a.output.with_name(f'{a.output.stem}_w{w}.jsonl')))
        for done in as_completed(jobs):
            done.result()
