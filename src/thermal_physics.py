"""가상 2차원 기판의 정상상태 열전도. SI 단위, 셀 중심 유한체적법.

-k*t*Laplacian(T-Tambient) + h*(T-Tambient) = q [W/m²].
왼쪽 중앙 25~75%는 25°C 열싱크, 다른 가장자리는 단열이다.
가우스 열원은 실제 직사각형 칩을 단순화한 모델이며 실제 PCB 측정값이 아니다.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import factorized, cg, LinearOperator


@dataclass(frozen=True)
class Config:
    size_m: float = 0.1
    conductivity: float = 15.0
    thickness_m: float = 0.002
    convection: float = 8.0
    ambient_c: float = 25.0
    sigma_fraction: float = 0.045
    margin: float = 0.12
    min_distance: float = 0.20


BASE_POWERS = np.array([2.0, 1.5, 1.0, 0.8])
INITIAL_POSITIONS = np.array([[.39,.39],[.63,.39],[.39,.63],[.63,.63]])


def validate_layout(positions, powers, config=Config()):
    p, w = np.asarray(positions, float), np.asarray(powers, float)
    if p.shape != (4, 2) or w.shape != (4,):
        raise ValueError('부품 4개의 x, y 좌표와 발열량을 입력하세요.')
    if not np.isfinite(p).all() or not np.isfinite(w).all():
        raise ValueError('좌표와 발열량은 유한한 숫자여야 합니다.')
    if np.any(p < config.margin-1e-7) or np.any(p > 1-config.margin+1e-7):
        raise ValueError('부품 중심 좌표는 12~88 mm 범위여야 합니다.')
    if np.any(w <= 0):
        raise ValueError('발열량은 0보다 커야 합니다.')
    distances = np.linalg.norm(p[:,None,:]-p[None,:,:],axis=-1)
    if np.min(distances[np.triu_indices(4,1)]) < config.min_distance-1e-6:
        raise ValueError('부품 중심 사이에 20 mm 이상 간격이 필요합니다.')
    return p,w


def random_layout(rng, config=Config()):
    positions=[]
    for _ in range(4):
        for attempt in range(10000):
            p=rng.uniform(config.margin,1-config.margin,2)
            if all(np.linalg.norm(p-other)>=config.min_distance for other in positions):
                positions.append(p); break
        else:
            raise RuntimeError('배치 생성 실패')
    return np.array(positions)


def power_map(positions,powers,n=32,config=Config()):
    """셀 면적을 곱한 공간 적분이 부품 총 발열량[W]과 일치하도록 정규화."""
    c=(np.arange(n)+.5)/n
    x,y=np.meshgrid(c,c)
    d2=(x[None]-np.asarray(positions)[:,0,None,None])**2+(y[None]-np.asarray(positions)[:,1,None,None])**2
    blobs=np.exp(-d2/(2*config.sigma_fraction**2))
    blobs/=blobs.sum(axis=(1,2),keepdims=True)*(config.size_m/n)**2
    return np.einsum('i,ijk->jk',np.asarray(powers),blobs)


class HeatSolver:
    def __init__(self,n=32,config=Config(),all_dirichlet=False):
        self.n=n; self.config=config; self.dx=config.size_m/n
        self.g=config.conductivity*config.thickness_m/self.dx**2
        self.sink=np.zeros((n,n),bool)
        yy=(np.arange(n)+.5)/n
        self.sink[:,0]=(yy>=.25)&(yy<=.75)
        self.boundary_faces=np.zeros((n,n))
        a=lil_matrix((n*n,n*n),dtype=float)
        for j in range(n):
            for i in range(n):
                row=j*n+i; diagonal=config.convection
                for dj,di in [(0,-1),(0,1),(-1,0),(1,0)]:
                    jj,ii=j+dj,i+di
                    if 0<=jj<n and 0<=ii<n:
                        a[row,jj*n+ii]=-self.g; diagonal+=self.g
                    elif all_dirichlet or (i==0 and di==-1 and self.sink[j,i]):
                        # Boundary lies half a cell from the center: conductance 2*g.
                        diagonal+=2*self.g; self.boundary_faces[j,i]+=1
                a[row,row]=diagonal
        self.matrix=a.tocsc(); self.solve_linear=factorized(self.matrix)

    def solve(self,q):
        q=np.asarray(q,float)
        if q.shape != (self.n,self.n) or not np.isfinite(q).all():
            raise ValueError('열원 격자 크기 또는 값이 잘못되었습니다.')
        return self.solve_linear(q.ravel()).reshape(q.shape)+self.config.ambient_c

    def evaluate(self,positions,powers):
        return self.solve(power_map(positions,powers,self.n,self.config))

    def energy_balance(self,q,temperature):
        theta=temperature-self.config.ambient_c; area=self.dx**2
        incoming=float(q.sum()*area)
        convection=float(self.config.convection*theta.sum()*area)
        sink=float((2*self.g*self.boundary_faces*theta).sum()*area)
        return dict(input_w=incoming,convection_w=convection,sink_w=sink,
                    relative_error=abs(incoming-convection-sink)/max(abs(incoming),1e-12))

    def solve_independent_cg(self,q):
        """행렬 분해와 독립적으로 작성한 이웃 차분 연산 + CG로 같은 격자 교차 확인."""
        def matvec(flat):
            t=flat.reshape(self.n,self.n)
            out=self.config.convection*t.copy()
            dx=t[:,1:]-t[:,:-1]; dy=t[1:,:]-t[:-1,:]
            out[:,1:]+=self.g*dx; out[:,:-1]-=self.g*dx
            out[1:,:]+=self.g*dy; out[:-1,:]-=self.g*dy
            out+=2*self.g*self.boundary_faces*t
            return out.ravel()
        operator=LinearOperator(self.matrix.shape,matvec=matvec,dtype=float)
        result,info=cg(operator,np.asarray(q).ravel(),rtol=1e-11,atol=1e-10,maxiter=6000)
        if info!=0: raise RuntimeError(f'CG 수렴 실패: {info}')
        return result.reshape(self.n,self.n)+self.config.ambient_c


def physics_checks():
    cfg=Config(); solver=HeatSolver(32,cfg)
    q=power_map(INITIAL_POSITIONS,BASE_POWERS,32,cfg)
    t=solver.solve(q)
    result={'zero_source_error_k':float(np.abs(solver.solve(np.zeros_like(q))-cfg.ambient_c).max()),
            'power_integral_error_w':float(abs(q.sum()*solver.dx**2-BASE_POWERS.sum())),
            'independent_cg_max_error_k':float(np.abs(t-solver.solve_independent_cg(q)).max()),
            'energy_balance':solver.energy_balance(q,t)}
    errors=[]
    for n in [16,32,64]:
        # Manufactured smooth solution theta=sin(pi*x/L)*sin(pi*y/L), all edges 0.
        s=HeatSolver(n,cfg,all_dirichlet=True)
        a=(np.arange(n)+.5)/n
        exact=np.sin(np.pi*a[:,None])*np.sin(np.pi*a[None,:])
        forcing=(2*cfg.conductivity*cfg.thickness_m*(np.pi/cfg.size_m)**2+cfg.convection)*exact
        error=float(np.sqrt(np.mean((s.solve(forcing)-cfg.ambient_c-exact)**2)))
        errors.append({'n':n,'rmse_k':error})
    result['manufactured_solution']=errors
    assert result['zero_source_error_k']<1e-10
    assert result['power_integral_error_w']<1e-10
    assert result['independent_cg_max_error_k']<1e-6
    assert result['energy_balance']['relative_error']<1e-9
    assert errors[0]['rmse_k']/errors[1]['rmse_k']>3.8
    assert errors[1]['rmse_k']/errors[2]['rmse_k']>3.8
    return result
