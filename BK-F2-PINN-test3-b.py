import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import os
import time
import copy
import math

# ==========================================
# 0. 全局配置
# ==========================================
OUTPUT_DIR = "output_new1"
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "F2_ALL_avg_totalerr_ivar.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# 方案 1 (Bootstrap) 设置
ENSEMBLE_SEEDS = [42, 100, 2023, 888, 777] 
SUBSAMPLE_RATIO = 0.8  
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"运行设备: {device} | Bootstrap Ratio: {SUBSAMPLE_RATIO}")

# === 绘图风格优化 (大字体) ===
def apply_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 14,          # 全局字体
        'axes.labelsize': 15,
        'axes.titlesize': 15,
        'legend.fontsize': 12,    
        'xtick.labelsize': 13,
        'ytick.labelsize': 13,
        'lines.linewidth': 2.5,
        'figure.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'mathtext.fontset': 'stix',
    })
apply_style()

TARGETS = [
    (2.0, "EPJC", None), (2.5, "EPJC", None), (3.5, "EPJC", None),
    (5.0, "EPJC", None), (6.5, "EPJC", None), (8.5, "EPJC", None),
    (12.0,"EPJC", None), (15.0,"EPJC", None), (20.0,"EPJC", None),
    (25.0,"EPJC", None), (35.0,"EPJC", None), (45.0,"EPJC", None),
]

# ==========================================
# 1. 物理常数 & 解析解
# ==========================================
class PhysicsConstants:
    m_u, m_d, m_s = 0.14, 0.14, 0.14
    m_c = 1.4
    e_u, e_d, e_s = 2./3., -1./3., -1./3.
    e_c = 2./3.
    Nc = 3.0
    LambdaQCD = 0.2
    asbar = 0.191      
    L_min, L_max = -10.0, 15.0  
    num_L_points, num_z_points = 256, 32

def analytical_n_ic(L, Y, A0, A1, A2, theta):
    if not isinstance(A0, torch.Tensor): A0 = torch.tensor(A0, device=L.device)
    if not isinstance(A1, torch.Tensor): A1 = torch.tensor(A1, device=L.device)
    if not isinstance(A2, torch.Tensor): A2 = torch.tensor(A2, device=L.device)
    if not isinstance(theta, torch.Tensor): theta = torch.tensor(theta, device=L.device)
    A2 = torch.clamp(A2, min=1e-5) 
    A0 = torch.clamp(A0, min=1e-5)
    Y = torch.clamp(Y, min=0.1)
    num = A0 * torch.exp( (5.0/3.0) * A0 * Y )
    denom_t1 = torch.exp( (5.0/6.0) * A0 * Y )
    sqrt_fac = torch.sqrt(A0 / (6.0 * A2))
    exponent = -theta + sqrt_fac * (L - A1 * Y)
    exponent = torch.clamp(exponent, max=50.0) 
    denom_t2 = torch.exp(exponent)
    return num / ((denom_t1 + denom_t2)**2 + 1e-8)

# ==========================================
# 2. 模型定义
# ==========================================
class LearnableParams(nn.Module):
    def __init__(self):
        super().__init__()
        scale = 1.0 / 0.191 
        self._log_A0 = nn.Parameter(torch.log(torch.tensor(0.696)))
        self._log_A1 = nn.Parameter(torch.log(torch.tensor(0.661 * scale))) 
        self._log_A2 = nn.Parameter(torch.log(torch.tensor(0.112 * scale)))
        self._log_Rp = nn.Parameter(torch.log(torch.tensor(5.484)))
        self.theta = nn.Parameter(torch.tensor([-0.463]))
    def unpack(self):
        return (torch.exp(self._log_A0), torch.exp(self._log_A1), 
                torch.exp(self._log_A2), self.theta, torch.exp(self._log_Rp))

class NNet(nn.Module):
    def __init__(self, norm_stats):
        super().__init__()
        self.stats = norm_stats
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1), nn.Sigmoid() 
        )
    def forward(self, L_phys, Y_phys):
        L_norm = (L_phys - self.stats['L_mean']) / self.stats['L_std']
        Y_norm = (Y_phys - self.stats['Y_mean']) / self.stats['Y_std']
        return self.net(torch.cat([L_norm, Y_norm], dim=1))

# ==========================================
# 3. 物理计算层
# ==========================================
class F2Calculator(nn.Module):
    def __init__(self, consts: PhysicsConstants):
        super().__init__()
        self.c = consts
        self.L_vals = torch.linspace(self.c.L_min, self.c.L_max, self.c.num_L_points).to(device)
        self.dL = (self.L_vals[1] - self.L_vals[0]).item()
        self.k_vals = self.c.LambdaQCD * torch.exp(self.L_vals / 2.0)
        self.z_vals = torch.linspace(0.002, 0.998, self.c.num_z_points).to(device)
        self.dz = (self.z_vals[1] - self.z_vals[0]).item()
        self.flavors = [(self.c.m_u, self.c.e_u), (self.c.m_d, self.c.e_d),
                        (self.c.m_s, self.c.e_s), (self.c.m_c, self.c.e_c)]

    def compute_wavefunction_sq(self, k, z, Q2, mf, ef):
        z_1mz = z * (1 - z)
        Q_bar2 = z_1mz * Q2 + mf**2
        k2 = k**2
        denom_base = torch.clamp(k2 + 4 * Q_bar2, min=1e-8)
        sqrt_denom = torch.sqrt(k2 * denom_base)
        prefactor = (4 * Q_bar2 / denom_base)**2 * (ef**2)
        Q_bar = torch.sqrt(Q_bar2)
        arg_asinh = k / (2 * Q_bar + 1e-8)
        asinh_term = torch.asinh(arg_asinh)
        term1 = (z**2 + (1-z)**2) * ((4*(k2+Q_bar2)/sqrt_denom)*asinh_term + (k2-2*Q_bar2)/(2*Q_bar2 + 1e-8))
        term2 = ((4*Q2*(z_1mz**2)+mf**2)/Q_bar2) * ((k2+Q_bar2)/Q_bar2 - ((4*Q_bar2**2+2*Q_bar2*k2+k2**2)/(Q_bar2*sqrt_denom))*asinh_term)
        return prefactor * (term1 + term2)

    def forward(self, nnet, pars, x_batch, Q2_batch, Y_batch):
        batch_size = x_batch.shape[0]
        Y_expanded = Y_batch.repeat(1, self.c.num_L_points).view(-1, 1)
        L_expanded = self.L_vals.repeat(batch_size, 1).view(-1, 1)      
        A0, _, _, _, Rp = pars.unpack()
        
        N01 = nnet(L_expanded, Y_expanded)
        N_grid = (A0 * N01).view(batch_size, self.c.num_L_points, 1)
        
        k_grid_b = self.k_vals.reshape(1, -1, 1)
        z_grid_b = self.z_vals.reshape(1, 1, -1)
        Q2_grid_b = Q2_batch.reshape(batch_size, 1, 1)
        
        total_psi = 0.0
        for mf, ef in self.flavors:
            total_psi += self.compute_wavefunction_sq(k_grid_b, z_grid_b, Q2_grid_b, mf, ef)
            
        integral_total = torch.sum(torch.sum(total_psi * N_grid, dim=2) * self.dz, dim=1, keepdim=True) * (self.dL * 0.5)
        return ((Q2_batch * Rp**2 * self.c.Nc) / (4 * np.pi**2)) * integral_total

    def forward_analytical(self, A0, A1, A2, theta, Rp, x_batch, Q2_batch, Y_batch):
        batch_size = x_batch.shape[0]
        Y_expanded = Y_batch.repeat(1, self.c.num_L_points).view(-1, 1)
        L_expanded = self.L_vals.repeat(batch_size, 1).view(-1, 1)
        N_val = analytical_n_ic(L_expanded, Y_expanded, A0, A1, A2, theta)
        N_grid = N_val.view(batch_size, self.c.num_L_points, 1)
        
        k_grid_b = self.k_vals.reshape(1, -1, 1)
        z_grid_b = self.z_vals.reshape(1, 1, -1)
        Q2_grid_b = Q2_batch.reshape(batch_size, 1, 1)
        total_psi = 0.0
        for mf, ef in self.flavors:
            total_psi += self.compute_wavefunction_sq(k_grid_b, z_grid_b, Q2_grid_b, mf, ef)
        
        integral_total = torch.sum(torch.sum(total_psi * N_grid, dim=2) * self.dz, dim=1, keepdim=True) * (self.dL * 0.5)
        return ((Q2_batch * Rp**2 * self.c.Nc) / (4 * np.pi**2)) * integral_total

def pde_residual(nnet, pars, Lc, Yc):
    A0, A1, A2, _, _ = pars.unpack()
    N = A0 * nnet(Lc, Yc)
    grads = torch.autograd.grad(N, [Lc, Yc], torch.ones_like(N), create_graph=True, retain_graph=True)
    dN_dL, dN_dY = grads[0], grads[1]
    d2N_dL2 = torch.autograd.grad(dN_dL, Lc, torch.ones_like(dN_dL), create_graph=True)[0]
    return dN_dY - (A0 * N - N * N - A1 * dN_dL + A2 * d2N_dL2)

# ==========================================
# 4. 数据加载
# ==========================================
def _normalize_src(series: pd.Series):
    up = series.astype(str).str.upper()
    return np.where(up.str.contains("JHEP"), "JHEP",
           np.where(up.str.contains("EPJC"), "EPJC", "OTHER"))

def load_and_normalize_data(seed=None):
    if not os.path.exists(DATA_FILE): raise FileNotFoundError(f"Missing {DATA_FILE}")
    df = pd.read_csv(DATA_FILE)
    df.columns = [c.strip() for c in df.columns]
    df["SRC"] = _normalize_src(df["datasource"])
    
    dfs = []
    for q2_target, ds_keyword, _ in TARGETS:
        mask = ((df["Q2"] > q2_target * 0.98) & (df["Q2"] < q2_target * 1.02) & 
                (df["SRC"] == ds_keyword))
        subset = df[mask]
        if len(subset) > 0: dfs.append(subset)
    df_clean = pd.concat(dfs).reset_index(drop=True)
    
    x_all = df_clean["x"].values.astype(np.float32)
    Y_all = 0.191 * np.log(1.0 / x_all)
    norm_stats = {
        'Y_mean': torch.tensor(Y_all.mean(), device=device),
        'Y_std': torch.tensor(Y_all.std(), device=device),
        'L_mean': torch.tensor(2.0, device=device), 
        'L_std': torch.tensor(5.0, device=device)
    }
    
    if seed is not None:
        np.random.seed(seed)
        sample_size = int(SUBSAMPLE_RATIO * len(df_clean))
        train_indices = np.random.choice(len(df_clean), sample_size, replace=False)
        all_indices = np.arange(len(df_clean))
        test_indices = np.setdiff1d(all_indices, train_indices)
    else:
        train_indices = np.arange(len(df_clean))
        test_indices = []

    def build_tensors(indices):
        if len(indices) == 0: return None
        sub = df_clean.iloc[indices]
        return {
            'x': torch.tensor(sub["x"].values.astype(np.float32).reshape(-1,1), dtype=torch.float32, device=device),
            'Q2': torch.tensor(sub["Q2"].values.astype(np.float32).reshape(-1,1), dtype=torch.float32, device=device),
            'F2': torch.tensor(sub["F2"].values.astype(np.float32).reshape(-1,1), dtype=torch.float32, device=device),
            'Y': torch.tensor((0.191 * np.log(1.0/sub["x"].values.astype(np.float32))).reshape(-1,1), dtype=torch.float32, device=device)
        }

    train_tensors = build_tensors(train_indices)
    test_tensors = build_tensors(test_indices)
    
    df_clean['set'] = 'test'
    if len(train_indices) > 0: df_clean.iloc[train_indices, df_clean.columns.get_loc('set')] = 'train'
    
    return train_tensors, test_tensors, df_clean, norm_stats

# ==========================================
# 5. 训练函数
# ==========================================
def train_single_model(seed, train_tensors, test_tensors, norm_stats, model_id):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    nnet = NNet(norm_stats).to(device)
    pars = LearnableParams().to(device)
    f2_calc = F2Calculator(PhysicsConstants()).to(device)
    
    optimizer = torch.optim.Adam([
        {'params': nnet.parameters(), 'lr': 1e-3},
        {'params': pars.parameters(), 'lr': 1e-3} 
    ], weight_decay=1e-5)
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)
    
    L_rand = (torch.rand(2000, 1, device=device)*20.0 - 5.0).requires_grad_(True)
    Y_rand = (torch.rand(2000, 1, device=device)*2.5 + 0.5).requires_grad_(True)
    L_IC_grid = torch.linspace(-5, 15, 200).reshape(-1,1).to(device)
    Y_IC_grid = torch.full_like(L_IC_grid, 1.0)
    L_BC_grid = (torch.rand(1000,1,device=device)*5.0 + 15.0).requires_grad_(True)
    Y_BC_grid = (torch.rand(1000,1,device=device)*2.5 + 0.5).requires_grad_(True)
    
    EPOCHS = 10000 
    PHASE1 = 1000
    loss_history = []
    
    print(f"\n--- Training Model {model_id} (Seed {seed}) ---")
    
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        loss_pde = torch.mean(pde_residual(nnet, pars, L_rand, Y_rand)**2)
        
        A0, A1, A2, theta, _ = pars.unpack()
        N_PINN_IC = A0 * nnet(L_IC_grid, Y_IC_grid)
        with torch.no_grad():
             N_IC_r = analytical_n_ic(L_IC_grid, Y_IC_grid, A0, A1, A2, theta)
        loss_ic = torch.mean((N_PINN_IC - N_IC_r)**2)
        
        N_BC = A0 * nnet(L_BC_grid, Y_BC_grid)
        loss_bc = torch.mean(N_BC**2)
        
        loss_data_train = torch.tensor(0.0, device=device)
        if epoch > PHASE1:
            pred_train = f2_calc(nnet, pars, train_tensors['x'], train_tensors['Q2'], train_tensors['Y'])
            loss_data_train = torch.mean(((pred_train - train_tensors['F2']) / (train_tensors['F2'] + 1e-6))**2)
            
        loss_data_test = torch.tensor(0.0, device=device)
        if epoch > PHASE1 and test_tensors is not None:
            with torch.no_grad():
                pred_test = f2_calc(nnet, pars, test_tensors['x'], test_tensors['Q2'], test_tensors['Y'])
                loss_data_test = torch.mean(((pred_test - test_tensors['F2']) / (test_tensors['F2'] + 1e-6))**2)
            
        if epoch <= PHASE1:
            w_pde, w_ic, w_bc, w_data = 10.0, 10.0, 10.0, 0.0
        else:
            if epoch == PHASE1 + 1:
                for pg in optimizer.param_groups: pg['lr'] = 5e-4
            w_pde, w_ic, w_bc, w_data = 2.0, 0.01, 5.0, 10.0
            
        loss = w_pde*loss_pde + w_ic*loss_ic + w_bc*loss_bc + w_data*loss_data_train
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nnet.parameters(), 1.0)
        optimizer.step()
        scheduler.step(loss)
        
        if epoch % 100 == 0:
            loss_history.append({'epoch': epoch, 'total': loss.item(), 'pde': loss_pde.item(), 'train': loss_data_train.item(), 'test': loss_data_test.item()})
            
    return nnet, pars, loss_history

# ==========================================
# 6. 集成运行 & 绘图 & 保存
# ==========================================
def run_ensemble_and_plot():
    _, _, df_raw_full, norm_stats = load_and_normalize_data(seed=None)
    f2_calc = F2Calculator(PhysicsConstants()).to(device)
    
    models = []
    params_list = []
    all_loss = []
    
    # 1. 训练
    for i, seed in enumerate(ENSEMBLE_SEEDS):
        train_sub, test_sub, _, _ = load_and_normalize_data(seed=seed)
        net, par, hist = train_single_model(seed, train_sub, test_sub, norm_stats, i+1)
        net.cpu(); par.cpu()
        models.append(net); params_list.append(par); all_loss.append(pd.DataFrame(hist).assign(seed=seed))
        
        torch.save({'net': net.state_dict(), 'pars': par.state_dict()}, os.path.join(OUTPUT_DIR, f"model_seed_{seed}.pth"))
        
        pA0, pA1, pA2, pTh, pRp = par.unpack()
        print(f"  -> Done. A1={pA1.item():.4f}, Rp={pRp.item():.4f}")

    # 2. 保存 Loss & Plot (8x6)
    loss_df = pd.concat(all_loss)
    loss_df.to_csv(os.path.join(OUTPUT_DIR, "loss_history.csv"), index=False)
    
    # === 平滑处理 (Rolling Mean) ===
    # 窗口大小 5 (epoch间隔100, 所以是500个epoch平均)
    window = 5 
    l = loss_df[loss_df['seed'] == ENSEMBLE_SEEDS[0]].copy() # 只画第一个种子
    l['total_smooth'] = l['total'].rolling(window=window, min_periods=1).mean()
    l['pde_smooth'] = l['pde'].rolling(window=window, min_periods=1).mean()
    l['train_smooth'] = l['train'].rolling(window=window, min_periods=1).mean()
    l['test_smooth'] = l['test'].rolling(window=window, min_periods=1).mean()
    
    plt.figure(figsize=(8, 6))
    plt.plot(l['epoch'], l['total_smooth'], label='Total Loss', color='black', alpha=0.5, lw=2)
    plt.plot(l['epoch'], l['pde_smooth'], ls='--', label='PDE Loss', color='green', lw=2)
    plt.plot(l['epoch'], l['train_smooth'], label='Train Loss', color='#1f77b4', lw=2) 
    plt.plot(l['epoch'], l['test_smooth'], label='Test Loss', color='#d62728', ls=':', lw=2) 
    plt.yscale('log'); plt.legend(loc='upper right'); 
    plt.xlabel('Epochs'); plt.ylabel('Loss')
    ymin = min(l['pde'].min(), l['train'].replace(0, np.nan).min())
    ymax = max(l['total'].max(), 10.0)
    plt.ylim(ymin*0.5, ymax*2.0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "Loss_Curve.pdf")); plt.close()

    # 3. 保存参数
    param_data = []
    for i, par in enumerate(params_list):
        par.to(device)
        A0, A1, A2, Th, Rp = par.unpack()
        param_data.append([ENSEMBLE_SEEDS[i], A0.item(), A1.item(), A2.item(), Th.item(), Rp.item()])
        par.cpu()
    pd.DataFrame(param_data, columns=['Seed','A0','A1','A2','Theta','Rp']).to_csv(os.path.join(OUTPUT_DIR, "final_params.csv"), index=False)
    
    # 4. F2 Fit (20x12) - 回归科学计数法
    _, _, df_seed1, _ = load_and_normalize_data(seed=ENSEMBLE_SEEDS[0])
    
    fig, axes = plt.subplots(3, 4, figsize=(20, 12)) 
    axes = axes.flatten()
    f2_export = []
    
    # 图例
    COLOR_TRAIN = '#1f77b4'
    COLOR_TEST = '#d62728'
    COLOR_PRED = '#8E44AD'
    legend_handles = [
        Line2D([0], [0], color=COLOR_PRED, lw=3, label='PINN Mean'),
        Patch(facecolor=COLOR_PRED, alpha=0.3, label='Uncertainty (2σ)'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor=COLOR_TRAIN, markersize=8, label='Train Data'),
        Line2D([0], [0], marker='x', color=COLOR_TEST, markersize=8, markeredgewidth=2, lw=0, label='Test Data')
    ]
    
    # Ref
    REF_A0, REF_A2, REF_THETA, REF_RP = 0.696, 0.112, -0.463, 5.484
    REF_A1_INPUT = 0.611 
    
    for i, (q2, src, _) in enumerate(TARGETS):
        ax = axes[i]
        # Data
        sub_tr = df_seed1[(df_seed1["Q2"] > q2*0.98) & (df_seed1["Q2"] < q2*1.02) & (df_seed1['set']=='train')]
        sub_te = df_seed1[(df_seed1["Q2"] > q2*0.98) & (df_seed1["Q2"] < q2*1.02) & (df_seed1['set']=='test')]
        
        # 绘制原始数据
        if len(sub_tr)>0: ax.errorbar(sub_tr["x"], sub_tr["F2"], yerr=sub_tr["totalerr"], fmt='o', color=COLOR_TRAIN, ms=5, alpha=0.7)
        if len(sub_te)>0: ax.errorbar(sub_te["x"], sub_te["F2"], yerr=sub_te["totalerr"], fmt='x', color=COLOR_TEST, ms=7, markeredgewidth=2)
        
        # Preds
        if len(sub_tr)+len(sub_te) > 0:
            all_x = pd.concat([sub_tr["x"], sub_te["x"]])
            x_eval = np.logspace(np.log10(all_x.min()*0.7), np.log10(all_x.max()*1.3), 50)
            Y_eval = 0.191 * np.log(1.0/x_eval)
            x_t = torch.tensor(x_eval.reshape(-1,1), dtype=torch.float32, device=device)
            q2_t = torch.tensor(np.full((50,1), q2), dtype=torch.float32, device=device)
            y_t = torch.tensor(Y_eval.reshape(-1,1), dtype=torch.float32, device=device)
            
            preds = []
            for net, par in zip(models, params_list):
                net.to(device); par.to(device)
                with torch.no_grad(): preds.append(f2_calc(net, par, x_t, q2_t, y_t).cpu().numpy().flatten())
                net.cpu(); par.cpu()
            preds = np.array(preds); mu, std = preds.mean(0), preds.std(0)
            
            ax.plot(x_eval, mu, color=COLOR_PRED, lw=3)
            ax.fill_between(x_eval, mu-2*std, mu+2*std, color=COLOR_PRED, alpha=0.3)
            
            # Analytic Ref (只计算保存)
            with torch.no_grad():
                f2_ref = f2_calc.forward_analytical(
                    torch.tensor(REF_A0, device=device), torch.tensor(REF_A1_INPUT, device=device),
                    torch.tensor(REF_A2, device=device), torch.tensor(REF_THETA, device=device),
                    torch.tensor(REF_RP, device=device), x_t, q2_t, y_t
                ).cpu().numpy().flatten()
            
            for k in range(len(x_eval)): f2_export.append([q2, x_eval[k], mu[k], std[k], f2_ref[k]])
            
        ax.set_title(r'$Q^2=' + str(q2) + r'$ GeV$^2$')
        ax.set_xscale('log')
        
        # === 回归科学计数法 (10^-4, 10^-3) ===
        # 使用 LogFormatterMathtext
        ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0, numticks=12))
        ax.xaxis.set_major_formatter(ticker.LogFormatterMathtext(base=10.0))
        # 屏蔽次级刻度标签
        # ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        
        if len(sub_tr)+len(sub_te) > 0:
            ymin_d, ymax_d = min(sub_tr['F2'].min(), sub_te['F2'].min() if len(sub_te)>0 else 99), max(sub_tr['F2'].max(), sub_te['F2'].max() if len(sub_te)>0 else -99)
            errmax = sub_tr['totalerr'].max()
            margin = max(errmax * 4.0, (ymax_d-ymin_d)*0.4)
            ax.set_ylim(ymin_d-margin, ymax_d+margin)
            
        if i==0: ax.legend(handles=legend_handles, loc='lower left', frameon=True)
        
        # 移除 (x 10^-4)
        ax.set_xlabel(r'Bjorken $x$')
        if i%4==0: ax.set_ylabel(r'$F_2(x, Q^2)$')
        
        plt.tight_layout()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "F2_Fit_Final.pdf")); plt.close()
    pd.DataFrame(f2_export, columns=['Q2','x','Mean','Std','Ref']).to_csv(os.path.join(OUTPUT_DIR, "f2_predictions.csv"), index=False)

    # 5. N Plot (8x6)
    L_v = np.linspace(-10, 15, 200); k2_v = 0.04*np.exp(L_v); Y_v = [0.5, 1.5, 2.5, 3.5]
    fig, ax = plt.subplots(figsize=(8, 6))
    L_t = torch.tensor(L_v.reshape(-1,1), dtype=torch.float32, device=device)
    
    cmap = plt.get_cmap('viridis')
    colors = [cmap(i) for i in np.linspace(0, 0.9, len(Y_v))]
    
    for idx, yv in enumerate(Y_v):
        Y_t = torch.tensor(np.full((200,1), yv), dtype=torch.float32, device=device)
        ps = []
        for net, par in zip(models, params_list):
            net.to(device); par.to(device); A0=par.unpack()[0]
            with torch.no_grad(): ps.append((A0*net(L_t, Y_t)).cpu().numpy().flatten())
            net.cpu(); par.cpu()
        ps = np.array(ps); mu, std = ps.mean(0), ps.std(0)
        ax.plot(k2_v, mu, color=colors[idx], lw=2.5, label=f'Y={yv}')
        ax.fill_between(k2_v, mu-2*std, mu+2*std, color=colors[idx], alpha=0.2)
        
    ax.set_xscale('log'); ax.set_xlabel(r'$k^2$ (GeV$^2$)'); ax.set_ylabel(r'$N(k,Y)$')
    # ax.set_title(r'Evolution of Dipole Amplitude')
    ax.legend(loc='best')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "N_Amplitude.pdf")); plt.close()

if __name__ == "__main__":
    run_ensemble_and_plot()
    print("Done.")