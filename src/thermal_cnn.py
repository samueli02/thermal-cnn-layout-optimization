"""실제 CNN 학습과 좌표에 대한 자동미분을 이용한 배치 탐색."""
from pathlib import Path
import json, math, time, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import minimize
from thermal_physics import Config, HeatSolver, power_map, random_layout, validate_layout, BASE_POWERS

ROOT=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parents[1]
Q_SCALE=10000.0
T_SCALE=50.0


def seed_all(seed=42):
    np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.ReLU())


class ThermalCNN(nn.Module):
    """작은 U-Net: 열원 지도와 좌표 3채널 -> 온도 상승량 지도 1채널."""
    def __init__(self):
        super().__init__()
        self.e1=block(3,8); self.e2=block(8,16); self.e3=block(16,32)
        self.center=block(32,64)
        self.d3=block(96,32); self.d2=block(48,16); self.d1=block(24,8)
        self.out=nn.Conv2d(8,1,1)
    def forward(self,x):
        a=self.e1(x); b=self.e2(F.avg_pool2d(a,2)); c=self.e3(F.avg_pool2d(b,2))
        z=self.center(F.avg_pool2d(c,2))
        z=self.d3(torch.cat([F.interpolate(z,size=c.shape[-2:],mode='bilinear',align_corners=False),c],1))
        z=self.d2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        z=self.d1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.out(z)


def inputs(q):
    if q.ndim==2: q=q[None]
    n=q.shape[-1]; c=(np.arange(n,dtype=np.float32)+.5)/n
    x,y=np.meshgrid(c,c)
    return np.stack([q/Q_SCALE,np.broadcast_to(x,q.shape),np.broadcast_to(y,q.shape)],axis=1).astype(np.float32)


def generate_dataset(path,counts=(1600,200,200),seed=42):
    """각 배치 ID를 하나의 분할에만 할당. 시험 데이터는 학습/모델선택에서 제외."""
    rng=np.random.default_rng(seed); solver=HeatSolver(32)
    q_all=[]; t_all=[]; pos_all=[]; p_all=[]
    for i in range(sum(counts)):
        pos=random_layout(rng); powers=BASE_POWERS*rng.uniform(.75,1.25,4)
        q=power_map(pos,powers); temperature=solver.solve(q)
        q_all.append(q.astype('float32')); t_all.append(temperature.astype('float32'))
        pos_all.append(pos); p_all.append(powers)
    split=np.repeat(np.arange(3),counts)
    np.savez_compressed(path,q=np.array(q_all),temperature=np.array(t_all),
                        positions=np.array(pos_all),powers=np.array(p_all),split=split)
    return np.load(path)


def train(dataset,epochs=100,log=print):
    seed_all(); model=ThermalCNN()
    x=torch.from_numpy(inputs(dataset['q']))
    y=torch.from_numpy((dataset['temperature'][:,None]-25)/T_SCALE)
    train_ids=torch.from_numpy(np.where(dataset['split']==0)[0])
    val_ids=torch.from_numpy(np.where(dataset['split']==1)[0])
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=5e-5)
    history=[]; best=float('inf'); best_state=None; start=time.perf_counter()
    for epoch in range(epochs):
        model.train(); loss_sum=0.; count=0
        order=train_ids[torch.randperm(len(train_ids))]
        for ids in order.split(64):
            pred=model(x[ids]); target=y[ids]
            mse=F.mse_loss(pred,target)
            # 공간 미분 오차도 계산해 국소 온도 분포의 형태를 학습한다.
            gradient=F.mse_loss(pred[:,:,1:]-pred[:,:,:-1],target[:,:,1:]-target[:,:,:-1])
            gradient+=F.mse_loss(pred[:,:,:,1:]-pred[:,:,:,:-1],target[:,:,:,1:]-target[:,:,:,:-1])
            loss=mse+.2*gradient+.05*F.mse_loss(pred.amax((2,3)),target.amax((2,3)))
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            loss_sum+=float(loss.detach())*len(ids); count+=len(ids)
        model.eval()
        with torch.no_grad():
            val_pred=torch.cat([model(x[ids]) for ids in val_ids.split(64)])
            val_rmse=float(torch.sqrt(F.mse_loss(val_pred,y[val_ids])))*T_SCALE
        if val_rmse<best:
            best=val_rmse; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
            best_epoch=epoch+1
        history.append({'epoch':epoch+1,'train_loss':loss_sum/count,'val_rmse_k':val_rmse})
        scheduler.step()
        if epoch==0 or (epoch+1)%10==0:
            log(f'Epoch {epoch+1}/{epochs}: validation RMSE={val_rmse:.4f} K',flush=True)
    model.load_state_dict(best_state); model.eval()
    payload={'state_dict':model.state_dict(),'best_epoch':best_epoch,'val_rmse_k':best,
             'epochs':epochs,'training_seconds':time.perf_counter()-start,
             'seed':42,'config':Config().__dict__,'q_scale':Q_SCALE,'t_scale':T_SCALE}
    torch.save(payload,ROOT/'models/thermal_cnn.pt')
    (ROOT/'results/training_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    return model,payload,history


def load_model(path=None):
    torch.set_num_threads(4)
    path=Path(path) if path else ROOT/'models/thermal_cnn.pt'
    payload=torch.load(path,map_location='cpu',weights_only=True)
    model=ThermalCNN(); model.load_state_dict(payload['state_dict']); model.eval()
    return model,payload


def predict(model,q):
    with torch.no_grad():
        return model(torch.from_numpy(inputs(np.asarray(q,dtype=np.float32)))).numpy()[:,0]*T_SCALE+25


def differentiable_input(flat_positions,powers,n=32,config=Config()):
    """좌표 -> 정규화된 열원 지도. 픽셀 반올림 대신 매끄러운 가우스 분포 사용."""
    p=flat_positions.reshape(4,2)
    c=(torch.arange(n,dtype=p.dtype)+.5)/n
    yy,xx=torch.meshgrid(c,c,indexing='ij')
    distance=(xx[None]-p[:,0,None,None])**2+(yy[None]-p[:,1,None,None])**2
    blobs=torch.exp(-distance/(2*config.sigma_fraction**2))
    blobs=blobs/(blobs.sum((1,2),keepdim=True)*(config.size_m/n)**2)
    q=(blobs*torch.as_tensor(powers,dtype=p.dtype)[:,None,None]).sum(0)
    return torch.stack([q/Q_SCALE,xx,yy])[None]


def optimize(model,initial,powers,maxiter=70,callback=None):
    cfg=Config(); initial,powers=validate_layout(initial,powers,cfg)
    if np.any(powers<BASE_POWERS*.75) or np.any(powers>BASE_POWERS*1.25):
        raise ValueError('CNN 최적화는 학습 범위(각 부품 기본 발열량의 75~125%) 안에서 실행하세요.')
    # Double precision makes the objective/Jacobian checks and constrained optimizer stable.
    import copy
    opt_model=copy.deepcopy(model).double().eval()
    for parameter in opt_model.parameters(): parameter.requires_grad_(False)
    history=[]; cache={}
    def objective(v):
        key=np.asarray(v,dtype=float).tobytes()
        if cache.get('key')==key: return cache['value'],cache['grad']
        x=torch.tensor(v,dtype=torch.float64,requires_grad=True)
        theta=opt_model(differentiable_input(x,powers))[0,0]*T_SCALE
        # Smooth approximation to max; subtracting a constant does not change the optimum.
        tau=1.0
        value=tau*torch.logsumexp(theta.flatten()/tau,0)-tau*math.log(theta.numel())
        value.backward(); grad=x.grad.detach().numpy().copy()
        cache.update(key=key,value=float(value.detach()),grad=grad)
        return cache['value'],grad
    pairs=list(zip(*np.triu_indices(4,1)))
    def constraints(v):
        p=v.reshape(4,2)
        return np.array([np.sum((p[i]-p[j])**2)-cfg.min_distance**2 for i,j in pairs])
    def constraints_jac(v):
        p=v.reshape(4,2); out=np.zeros((len(pairs),8))
        for k,(i,j) in enumerate(pairs):
            d=2*(p[i]-p[j]); out[k,2*i:2*i+2]=d; out[k,2*j:2*j+2]=-d
        return out
    def record(v):
        if constraints(v).min()>=-1e-7:
            history.append({'iteration':len(history),'positions':v.reshape(4,2).tolist(),
                            'predicted_objective_k':objective(v)[0]})
        if callback: callback(len(history))
    record(initial.ravel())
    start=time.perf_counter()
    result=minimize(objective,initial.ravel(),method='SLSQP',jac=True,
                    bounds=[(cfg.margin,1-cfg.margin)]*8,
                    constraints={'type':'ineq','fun':constraints,'jac':constraints_jac},
                    callback=record,options={'maxiter':maxiter,'ftol':1e-7})
    if constraints(result.x).min()>=-1e-7: record(result.x)
    best=min(history,key=lambda h:h['predicted_objective_k'])
    positions=np.array(best['positions']); validate_layout(positions,powers)
    # Real solver evaluation happens AFTER surrogate-only candidate selection.
    return {'positions':positions.tolist(),'history':history,'seconds':time.perf_counter()-start,
            'optimizer_success':bool(result.success),'optimizer_message':str(result.message),
            'selection_rule':'Minimum CNN smooth-maximum objective among feasible iterates; no thermal solver used for selection.'}


def gradient_check(model,positions,powers):
    import copy
    m=copy.deepcopy(model).double().eval()
    x=torch.tensor(np.asarray(positions).ravel(),dtype=torch.float64,requires_grad=True)
    z=m(differentiable_input(x,powers))[0,0]*T_SCALE
    loss=torch.logsumexp(z.flatten(),0); loss.backward(); automatic=x.grad.detach().numpy()
    def value(v):
        with torch.no_grad():
            return float(torch.logsumexp((m(differentiable_input(torch.tensor(v,dtype=torch.float64),powers))*T_SCALE).flatten(),0))
    eps=1e-6; v=x.detach().numpy(); numeric=[]
    for i in range(8):
        step=np.zeros(8); step[i]=eps
        numeric.append((value(v+step)-value(v-step))/(2*eps))
    relative=float(np.linalg.norm(automatic-numeric)/max(np.linalg.norm(numeric),1e-12))
    return {'relative_l2_error':relative,'autograd':automatic.tolist(),'central_difference':numeric}
