"""데이터 생성 -> CNN 학습 -> 미사용 시험셋 평가 -> 배치 최적화 -> 독립 검증.

python src/run_experiment.py --train --epochs 100
python src/run_experiment.py  # 동봉 학습 모델로 평가와 최적화 재현
"""
from pathlib import Path
import argparse, json, time, csv, platform, hashlib
import numpy as np
import scipy
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from thermal_physics import Config, HeatSolver, power_map, random_layout, BASE_POWERS, INITIAL_POSITIONS, physics_checks
from thermal_cnn import ROOT, generate_dataset, train, load_model, predict, optimize, gradient_check, seed_all


def save_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def evaluate_test(model,dataset):
    ids=np.where(dataset['split']==2)[0]
    q=dataset['q'][ids]; actual=dataset['temperature'][ids]
    predicted=np.concatenate([predict(model,b) for b in np.array_split(q,max(1,len(q)//32))])
    error=predicted-actual
    # Baseline learned only from training: mean temperature map.
    mean=dataset['temperature'][dataset['split']==0].mean(0)
    metrics={'count':len(ids),'rmse_k':float(np.sqrt(np.mean(error**2))),
             'mae_k':float(np.mean(np.abs(error))),
             'r2_field':float(1-np.sum(error**2)/np.sum((actual-actual.mean())**2)),
             'peak_mae_k':float(np.mean(np.abs(predicted.max((1,2))-actual.max((1,2))))),
             'baseline_mean_map_rmse_k':float(np.sqrt(np.mean((actual-mean)**2))),
             'r2_peak':float(1-np.sum((predicted.max((1,2))-actual.max((1,2)))**2)/np.sum((actual.max((1,2))-actual.max((1,2)).mean())**2))}
    rows=[]
    for k,idx in enumerate(ids):
        rows.append({'sample_id':int(idx),'rmse_k':float(np.sqrt(np.mean(error[k]**2))),
                     'true_peak_c':float(actual[k].max()),'cnn_peak_c':float(predicted[k].max())})
    with (ROOT/'results/test_predictions.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return metrics,actual,predicted,rows


def validate_optimization(model,positions,powers,iterations=70):
    result=optimize(model,positions,powers,iterations)
    out=np.asarray(result['positions']); runs=[]
    for n in [32,64,96]:
        solver=HeatSolver(n)
        before=solver.evaluate(positions,powers); after=solver.evaluate(out,powers)
        runs.append({'grid':n,'initial_peak_c':float(before.max()),'optimized_peak_c':float(after.max()),
                     'reduction_k':float(before.max()-after.max()),
                     'rise_reduction_percent':float(100*(before.max()-after.max())/(before.max()-25))})
    result['validation']=runs
    result['verified_improvement']=bool(runs[-1]['reduction_k']>0)
    result['initial_positions']=np.asarray(positions).tolist(); result['powers_w']=np.asarray(powers).tolist()
    solver=HeatSolver(32); curves=[]
    for entry in result['history']:
        q=power_map(entry['positions'],powers)
        curves.append({'iteration':entry['iteration'],'cnn_peak_c':float(predict(model,q)[0].max()),
                       'solver_peak_c':float(solver.solve(q).max())})
    result['history_verification']=curves
    return result


def make_figures(test,actual,predicted,rows,result,history):
    out=ROOT/'results'; plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['epoch'] for r in history],[r['val_rmse_k'] for r in history],color='#2563eb')
    axes[0].set(xlabel='Epoch',ylabel='Validation RMSE (K)',title='Model selection uses validation only')
    a=actual.max((1,2)); p=predicted.max((1,2)); lim=[min(a.min(),p.min()),max(a.max(),p.max())]
    axes[1].scatter(a,p,s=12,alpha=.65); axes[1].plot(lim,lim,'k--')
    axes[1].set(xlabel='Numerical solver peak (°C)',ylabel='CNN peak (°C)',title=f"Held-out layouts: peak R² = {test['r2_peak']:.4f}")
    fig.tight_layout(); fig.savefig(out/'01_learning_and_test.png',dpi=160,bbox_inches='tight',pad_inches=.15); plt.close(fig)
    worst=int(np.argmax([r['rmse_k'] for r in rows]))
    fig,axes=plt.subplots(1,3,figsize=(11,3.6))
    lo,hi=actual[worst].min(),actual[worst].max()
    for ax,field,title in zip(axes,[actual[worst],predicted[worst],np.abs(actual[worst]-predicted[worst])],['Numerical reference','CNN prediction','Absolute error (K)']):
        im=ax.imshow(field,origin='lower',cmap='inferno',extent=[0,100,0,100],vmin=0 if title.startswith('Absolute') else lo,vmax=None if title.startswith('Absolute') else hi)
        ax.set(title=title,xlabel='x (mm)',ylabel='y (mm)'); fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle(f"Worst test layout, RMSE = {rows[worst]['rmse_k']:.3f} K",fontsize=12)
    fig.tight_layout(); fig.savefig(out/'02_worst_test_case.png',dpi=160,bbox_inches='tight',pad_inches=.15); plt.close(fig)
    solver=HeatSolver(96); powers=result['powers_w']
    pos=[result['initial_positions'],result['positions']]
    fields=[solver.evaluate(p,powers) for p in pos]
    fig,axes=plt.subplots(1,2,figsize=(10,4.4)); hi=max(f.max() for f in fields)
    for ax,field,p,title in zip(axes,fields,pos,['Initial layout','CNN-optimized layout']):
        im=ax.imshow(field,origin='lower',cmap='inferno',extent=[0,100,0,100],vmin=25,vmax=hi)
        pp=np.array(p)*100; ax.scatter(pp[:,0],pp[:,1],c='cyan',marker='x',s=40)
        for j,(x,y) in enumerate(pp): ax.text(x+2,y+2,str(j+1),color='cyan')
        ax.plot([0,0],[25,75],color='deepskyblue',lw=5)
        ax.set(title=f'{title}\nVerified peak = {field.max():.2f} °C',xlabel='x (mm)',ylabel='y (mm)')
        fig.colorbar(im,ax=ax,shrink=.8,label='°C')
    fig.suptitle('Independent 96 × 96 thermal recalculation',fontsize=13)
    fig.tight_layout(); fig.savefig(out/'03_layout_optimization.png',dpi=170,bbox_inches='tight',pad_inches=.15); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    h=result['history_verification']
    axes[0].plot([r['iteration'] for r in h],[r['cnn_peak_c'] for r in h],label='CNN')
    axes[0].plot([r['iteration'] for r in h],[r['solver_peak_c'] for r in h],label='Thermal recalculation')
    axes[0].set(xlabel='Feasible iterate',ylabel='Peak temperature (°C)',title='Optimization trace'); axes[0].legend()
    r=result['validation']; axes[1].plot([a['grid'] for a in r],[a['initial_peak_c'] for a in r],'o-',label='Initial')
    axes[1].plot([a['grid'] for a in r],[a['optimized_peak_c'] for a in r],'o-',label='Optimized')
    axes[1].set(xlabel='Cells per side',ylabel='Peak temperature (°C)',title='Grid refinement check'); axes[1].legend()
    fig.tight_layout(); fig.savefig(out/'04_trace_and_grid_check.png',dpi=160,bbox_inches='tight',pad_inches=.15); plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--train',action='store_true'); parser.add_argument('--epochs',type=int,default=100)
    parser.add_argument('--cases',type=int,default=5)
    args=parser.parse_args(); seed_all()
    for name in ['data','models','results']: (ROOT/name).mkdir(exist_ok=True)
    checks=physics_checks(); save_json(ROOT/'results/physics_checks.json',checks)
    dataset_path=ROOT/'data/thermal_dataset.npz'
    dataset=np.load(dataset_path) if dataset_path.exists() else generate_dataset(dataset_path)
    print('Dataset ready: 1600 train / 200 validation / 200 test layouts',flush=True)
    if args.train or not (ROOT/'models/thermal_cnn.pt').exists():
        model,payload,history=train(dataset,args.epochs)
    else:
        model,payload=load_model(); history=json.loads((ROOT/'results/training_history.json').read_text())
    test,actual,predicted,rows=evaluate_test(model,dataset)
    print('Test metrics:',test,flush=True)
    gradient=gradient_check(model,INITIAL_POSITIONS,BASE_POWERS)
    assert gradient['relative_l2_error']<1e-3,gradient
    result=validate_optimization(model,INITIAL_POSITIONS,BASE_POWERS)
    save_json(ROOT/'results/optimization.json',result)
    rng=np.random.default_rng(20261204); benchmarks=[]
    for i in range(args.cases):
        pos=random_layout(rng); r=validate_optimization(model,pos,BASE_POWERS,50)
        benchmarks.append({'case':i,'initial_positions':pos.tolist(),'positions':r['positions'],
                           'optimizer_success':r['optimizer_success'],'verified_improvement':r['verified_improvement'],
                           **r['validation'][-1]})
        print(f'Optimization test {i+1}/{args.cases}: reduction {r["validation"][-1]["reduction_k"]:.3f} K',flush=True)
    # Timing is measured rather than assuming CNN acceleration for this small grid.
    q=dataset['q'][-1]; solver=HeatSolver(32)
    predict(model,q); solver.solve(q)
    timings={}
    for name,fn in [('cnn',lambda:predict(model,q)),('factorized_solver',lambda:solver.solve(q))]:
        t=time.perf_counter()
        for _ in range(100): fn()
        timings[name+'_ms']=(time.perf_counter()-t)*10
    summary={'model':'Small U-Net CNN','data_source':'Locally generated synthetic finite-volume heat-conduction data; NOT HSLD or measured PCB data',
             'config':Config().__dict__,'split_counts':{'train':1600,'validation':200,'test':200},
             'training':{k:v for k,v in payload.items() if k!='state_dict'},'test':test,
             'gradient_check':gradient,'demo_optimization':result['validation'][-1],
             'additional_cases':benchmarks,'timing':timings,
             'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'torch':torch.__version__,'matplotlib':matplotlib.__version__},
             'limitations':['Synthetic fixed-material 2D steady-state model','Gaussian heat-source footprint, not detailed chip geometry','No guarantee of global optimum','CNN timing includes inference only; training and data generation are separate','Fine-grid recalculation is numerical verification, not experimental validation']}
    save_json(ROOT/'results/summary.json',summary)
    save_json(ROOT/'data/example_layout.json',{'positions_fraction':INITIAL_POSITIONS.tolist(),'powers_w':BASE_POWERS.tolist(),'config':Config().__dict__})
    save_json(ROOT/'data/dataset_metadata.json',{'source':summary['data_source'],'seed':42,'grid':32,'split_counts':summary['split_counts'],'sha256':hashlib.sha256(dataset_path.read_bytes()).hexdigest(),'config':Config().__dict__})
    make_figures(test,actual,predicted,rows,result,history)
    np.savetxt(ROOT/'results/initial_temperature_96.csv',HeatSolver(96).evaluate(INITIAL_POSITIONS,BASE_POWERS),delimiter=',')
    np.savetxt(ROOT/'results/optimized_temperature_96.csv',HeatSolver(96).evaluate(result['positions'],BASE_POWERS),delimiter=',')
    print('Complete. Results saved to',ROOT/'results',flush=True)


if __name__=='__main__': main()
