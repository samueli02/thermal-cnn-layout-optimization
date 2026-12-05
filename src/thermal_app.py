"""Thermal CNN Lab: Python 데스크톱 화면. 입력 -> 예측 -> 최적화 -> 정밀 검증."""
import json, threading, queue, sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from thermal_physics import HeatSolver, power_map, validate_layout, BASE_POWERS, INITIAL_POSITIONS
from thermal_cnn import ROOT, load_model, predict, optimize


class ThermalApp:
    def __init__(self,window):
        window.tk.call('tk', 'scaling', 96 / 72)
        self.window=window; self.window.title('Thermal CNN Lab | 열원 배치 최적화와 검증')
        self.window.geometry('1300x860'); self.window.minsize(1080,760)
        self.events=queue.Queue(); self.busy=False; self.last_result=None
        self.model,self.training=load_model()
        style=ttk.Style(); style.theme_use('clam')
        style.configure('TLabel',font=('맑은 고딕',10)); style.configure('TButton',font=('맑은 고딕',10),padding=7)
        style.configure('Title.TLabel',font=('맑은 고딕',19,'bold'))
        header=ttk.Frame(window,padding=(20,16)); header.pack(fill='x')
        ttk.Label(header,text='열원 배치 최적화와 검증',style='Title.TLabel').pack(anchor='w')
        ttk.Label(header,text='CNN 학습 모델로 온도를 예측하고, 부품 위치를 조정한 뒤 96×96 열해석으로 검증합니다.').pack(anchor='w',pady=(6,0))
        body=ttk.Frame(window,padding=(20,0,20,10)); body.pack(fill='both',expand=True)
        left=ttk.Frame(body,width=290); left.pack(side='left',fill='y',padx=(0,15)); left.pack_propagate(False)
        ttk.Label(left,text='부품 중심 좌표와 발열량',font=('맑은 고딕',12,'bold')).pack(anchor='w',pady=(5,10))
        grid=ttk.Frame(left); grid.pack(fill='x')
        for j,label in enumerate(['부품','x (mm)','y (mm)','발열 (W)']): ttk.Label(grid,text=label).grid(row=0,column=j,padx=4,pady=5)
        self.entries=[]
        for i in range(4):
            ttk.Label(grid,text=str(i+1)).grid(row=i+1,column=0)
            row=[]
            for j,value in enumerate([*list(INITIAL_POSITIONS[i]*100),BASE_POWERS[i]]):
                v=tk.StringVar(value=f'{value:g}'); ttk.Entry(grid,textvariable=v,width=7).grid(row=i+1,column=j+1,padx=3,pady=5); row.append(v)
            self.entries.append(row)
        ttk.Label(left,text='좌표 12~88 mm / 중심 간격 20 mm 이상\n가상 기판 100×100 mm, 왼쪽 중앙 냉각\n그 외 가장자리 단열, 주변 온도 25°C',wraplength=280).pack(anchor='w',pady=12)
        self.buttons=[]
        for label,fn in [('현재 배치 예측·계산',self.calculate),('CNN으로 배치 최적화·검증',self.optimize),('기본 배치로 되돌리기',self.reset),('결과 저장',self.save),('학습·시험 결과 보기',self.show_report)]:
            button=ttk.Button(left,text=label,command=fn); button.pack(fill='x',pady=4); self.buttons.append(button)
        self.status=tk.StringVar(value='학습 모델을 불러왔습니다.')
        ttk.Label(left,textvariable=self.status,wraplength=280,foreground='#245ba6').pack(anchor='w',pady=16)
        self.metrics=tk.StringVar(value='')
        ttk.Label(left,textvariable=self.metrics,wraplength=280).pack(anchor='w',pady=8)
        ttk.Label(left,text='수치 시뮬레이션 프로젝트입니다.\n실제 PCB 실측 검증은 포함하지 않습니다.\nCNN 출력의 개선 여부는 재계산 값으로 판단합니다.',wraplength=280,foreground='#666666').pack(side='bottom',anchor='w',pady=10)
        right=ttk.Frame(body); right.pack(side='left',fill='both',expand=True)
        self.figure=Figure(figsize=(9,7),dpi=100); self.canvas=FigureCanvasTkAgg(self.figure,master=right)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.window.after(100,self.poll); self.window.after(200,self.calculate)

    def read_inputs(self):
        data=np.array([[float(v.get()) for v in row] for row in self.entries])
        return validate_layout(data[:,:2]/100,data[:,2])

    def set_busy(self,value):
        self.busy=value
        for button in self.buttons: button.configure(state='disabled' if value else 'normal')

    def launch(self,work):
        if self.busy:return
        try: positions,powers=self.read_inputs()
        except (ValueError,TypeError) as exc: messagebox.showerror('입력 확인',str(exc)); return
        self.set_busy(True)
        def run():
            try: self.events.put(('done',work(positions,powers)))
            except Exception as exc: self.events.put(('error',str(exc)))
        threading.Thread(target=run,daemon=True).start()

    def calculate(self):
        self.status.set('CNN 예측과 열전도 계산 중...')
        def work(p,w):
            coarse=HeatSolver(32).evaluate(p,w); fine=HeatSolver(96).evaluate(p,w)
            cnn=predict(self.model,power_map(p,w))[0]
            outside=bool(np.any(w<BASE_POWERS*.75)|np.any(w>BASE_POWERS*1.25))
            return dict(mode='calculate',positions=p,powers=w,coarse=coarse,fine=fine,cnn=cnn,outside=outside)
        self.launch(work)

    def optimize(self):
        self.status.set('CNN의 좌표 미분으로 배치를 탐색 중...')
        def work(p,w):
            result=optimize(self.model,p,w,callback=lambda i:self.events.put(('progress',f'배치 탐색 중: 유효 후보 {i}개')))
            new=np.array(result['positions']); self.events.put(('progress','추천 배치를 96×96 격자로 정밀 검증 중...'))
            solver=HeatSolver(96)
            return dict(mode='optimize',positions=p,powers=w,optimized_positions=new,
                        initial=solver.evaluate(p,w),optimized=solver.evaluate(new,w),
                        cnn=predict(self.model,power_map(new,w))[0],optimization=result)
        self.launch(work)

    def poll(self):
        try:
            while True:
                kind,value=self.events.get_nowait()
                if kind=='progress': self.status.set(value)
                elif kind=='error':
                    self.set_busy(False); self.status.set('입력 또는 계산 조건을 확인하세요.'); messagebox.showerror('실행 오류',value)
                else:
                    self.set_busy(False); self.last_result=value; self.draw(value)
        except queue.Empty: pass
        self.window.after(100,self.poll)

    def draw(self,r):
        self.figure.clear()
        if r['mode']=='calculate':
            fields=[r['cnn'],r['coarse'],np.abs(r['cnn']-r['coarse']),r['fine']]
            titles=['CNN prediction (32×32)','Numerical reference (32×32)','Absolute error (K)','Fine-grid check (96×96)']
            rmse=float(np.sqrt(np.mean((r['cnn']-r['coarse'])**2)))
            self.metrics.set(f'CNN 예측 최고: {r["cnn"].max():.2f}°C\n열해석 최고: {r["fine"].max():.2f}°C\n같은 격자 예측 RMSE: {rmse:.3f} K')
            self.status.set('완료. 발열량이 학습 범위 밖이므로 CNN 예측에 주의하세요.' if r['outside'] else '계산 완료. CNN과 열해석 결과를 비교하세요.')
        else:
            fields=[r['initial'],r['optimized'],r['cnn'],power_map(r['optimized_positions'],r['powers'])]
            titles=['Initial: verified 96×96','Optimized: verified 96×96','Optimized: CNN prediction','Optimized power density (W/m²)']
            reduction=float(r['initial'].max()-r['optimized'].max())
            self.metrics.set(f'변경 전 최고: {r["initial"].max():.2f}°C\n변경 후 최고: {r["optimized"].max():.2f}°C\n검증된 감소량: {reduction:.2f} K\n\n추천 좌표 (mm)\n'+'\n'.join(f'{i+1}: ({x*100:.1f}, {y*100:.1f})' for i,(x,y) in enumerate(r['optimized_positions'])))
            self.status.set('열해석 재계산에서도 온도 감소를 확인했습니다.' if reduction>0 else '재계산에서 개선되지 않았습니다. 이 배치를 개선 결과로 채택하지 마세요.')
        vmax=max(float(f.max()) for f,title in zip(fields,titles) if 'error' not in title.lower() and 'density' not in title)
        for i,(field,title) in enumerate(zip(fields,titles)):
            ax=self.figure.add_subplot(2,2,i+1); special='error' in title.lower() or 'density' in title
            im=ax.imshow(field,origin='lower',cmap='inferno',extent=[0,100,0,100],vmin=0 if special else 25,vmax=None if special else vmax)
            ax.set(title=title,xlabel='x (mm)',ylabel='y (mm)'); self.figure.colorbar(im,ax=ax,shrink=.8)
            if not special:
                positions=r['positions'] if r['mode']=='calculate' or i==0 else r['optimized_positions']
                pp=np.array(positions)*100; ax.scatter(pp[:,0],pp[:,1],c='cyan',marker='x',s=25)
        self.figure.tight_layout(pad=2); self.canvas.draw()

    def reset(self):
        for i,row in enumerate(self.entries):
            for v,value in zip(row,[*list(INITIAL_POSITIONS[i]*100),BASE_POWERS[i]]): v.set(f'{value:g}')
        self.calculate()

    def save(self):
        if self.last_result is None:return
        folder=filedialog.askdirectory(title='결과를 저장할 폴더 선택')
        if not folder:return
        target=Path(folder); r=self.last_result
        self.figure.savefig(target/'thermal_result.png',dpi=160)
        serializable={}
        for k,v in r.items():
            if isinstance(v,np.ndarray):
                if v.ndim==2 and v.shape[0]>4: np.savetxt(target/f'{k}.csv',v,delimiter=',')
                else: serializable[k]=v.tolist()
            else: serializable[k]=v
        (target/'thermal_result.json').write_text(json.dumps(serializable,ensure_ascii=False,indent=2),encoding='utf-8')
        self.status.set(f'PNG·CSV·JSON 저장 완료: {target}')

    def show_report(self):
        path=ROOT/'results/summary.json'
        if not path.exists(): messagebox.showinfo('학습 결과','results/summary.json 파일이 필요합니다.'); return
        report=json.loads(path.read_text(encoding='utf-8')); t=report['test']
        messagebox.showinfo('학습에 사용하지 않은 시험 배치의 평가',
            f'학습 1,600 / 검증 200 / 시험 {t["count"]}개\n\nCNN 온도 지도 R²: {t["r2_field"]:.5f}\nRMSE: {t["rmse_k"]:.3f} K\n최고 온도 MAE: {t["peak_mae_k"]:.3f} K\n평균 지도 기준 RMSE: {t["baseline_mean_map_rmse_k"]:.3f} K\n\nR²는 가상 기판의 미사용 배치에 대한 예측 지표입니다.\n실제 제품의 정확도나 안전 인증을 의미하지 않습니다.')


def main():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    root=tk.Tk()
    try: app=ThermalApp(root)
    except Exception as exc:
        messagebox.showerror('프로그램 시작 오류',f'{exc}\n학습 모델과 실행 환경을 확인하세요.'); root.destroy(); raise
    if '--smoke' in sys.argv or '--smoke-optimize' in sys.argv:
        smoke_started=[False]
        def smoke_finish():
            if app.busy or app.last_result is None: root.after(500,smoke_finish); return
            if '--smoke-optimize' in sys.argv and not smoke_started[0]:
                smoke_started[0]=True; app.optimize(); root.after(500,smoke_finish); return
            app.figure.savefig(ROOT/'results/05_program_graph.png',dpi=140)
            r=app.last_result
            report={'mode':r['mode'],'completed':True}
            if r['mode']=='optimize': report['reduction_k']=float(r['initial'].max()-r['optimized'].max())
            (ROOT/'results/gui_smoke.json').write_text(json.dumps(report),encoding='utf-8')
            if sys.stdout: print('GUI startup, model inference and thermal calculation passed.',flush=True)
            root.destroy()
        root.after(1500,smoke_finish)
    root.mainloop()


if __name__=='__main__': main()
