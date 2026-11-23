import numpy as np
import sys
sys.path.append("E:/Project/Python")
from S_matrix.Layer import Layer
from S_matrix.Grating import Sinusoidal,Triangular,Blazed
from S_matrix.Homogeneous_isotropic_matrix import homogeneous_isotropic_matrix
from S_matrix.Layer_mode import layer_mode
from S_matrix.Star import Star
from S_matrix.Build_scatter_side import build_scatter_side
from S_matrix.CalcEffi import calcEffi
from S_matrix.Plot_Effi import Plot_Effi
from openpyxl import load_workbook
from S_matrix.CheckConvergence import CheckConvergence
import time
from matplotlib import pyplot as plt
from bisect import bisect_right

#添加粗糙度的尝试

def Set_Polarization(thetai,phi,wavelength,pTE,pTM,m,Nx,accuracy,grating,n,layers,Rough=False):
    '''
    thetai:x方向入射角
    phi:y方向入射角
    n1:入射介质折射率
    n2:基底介质折射率
    wavelength:波长
    pTE:TE分量
    pTM:TM分量
    m:截断数
    n:切片数
    '''
    Constant={}
    #========增加stack参数============
    if len(layers)>3:
        Constant['stack']=[(layer.n,layer.t) for layer in layers[1:-2]]
    else:
        Constant['stack']=[(layers[1].n,grating.depth)]
    Constant['Rough']=Rough
    Constant['thetai']=np.radians(thetai)
    Constant['phi']=np.radians(phi)
    n1=layers[0].n
    n2=layers[-1].n
    Constant['n1']=n1
    Constant['n2']=n2
    Constant['wavelength']=wavelength
    Constant['pTE']=pTE
    Constant['pTM']=pTM
    Constant['k0']=2*np.pi/wavelength
    Constant['n']=n
    n=[0,0,1]
    kinc=Constant['n1']*np.array([np.sin(Constant['thetai'])*np.cos(Constant['phi']),
                                  np.sin(Constant['thetai'])*np.sin(Constant['phi']),np.cos(Constant['thetai'])])
    Constant['kinc']=kinc
    if thetai==0:
        aTE=[0,1,0]
    else:
        aTE=np.cross(n,Constant['kinc'])/np.linalg.norm(np.cross(n,Constant['kinc']))
    aTM=np.cross(Constant['kinc'],aTE)/np.linalg.norm(np.cross(Constant['kinc'],aTE))
    p=np.dot(pTE,aTE)+np.dot(pTM,aTM)
    p=p/np.linalg.norm(p)
    Constant['p']=p
    Constant['n_Tr']=2*m+1#Truncation number
    Constant['period']=grating.T
    Constant['depth_max']=grating.depth
    Constant['fill_factor']=grating.fill_factor
    Constant['mx']=np.arange(-(Constant['n_Tr']//2),Constant['n_Tr']//2+1)
    Constant['my']=np.arange(-(Constant['n_Tr']//2),Constant['n_Tr']//2+1)
    Constant['Nx']=Nx#x方向上的傅里叶快速变换采样数
    Constant['accuracy']=accuracy
    kx=np.diag(kinc[0]-2*np.pi*Constant['mx']/Constant['k0']/Constant['period'])
    kx=kx.astype('complex')
    Constant['kx']=kx
    ky=np.zeros((Constant['n_Tr'],Constant['n_Tr']))
    ky=ky.astype('complex')
    Constant['ky']=ky
    #====================计算反射侧========================
    kzref=np.zeros((Constant['n_Tr'],Constant['n_Tr']),dtype=complex)
    temp=Constant['n1']**2
    for i in range(Constant['n_Tr']):
        kzref[i,i]=np.sqrt(temp-kx[i,i]**2-ky[i,i]**2,dtype=complex)
    Constant['kzref']=kzref
    Ref_mask=np.abs(np.imag(np.diag(Constant['kzref'])))<Constant['accuracy']
    Ref_set=Constant['mx'][Ref_mask]
    Ref_set_ind=np.where(Ref_mask)
    Constant['Ref_set']=Ref_set
    Constant['Ref_set_ind']=Ref_set_ind
    #==================计算透射侧=============================
    kztrn=np.zeros((Constant['n_Tr'],Constant['n_Tr']),dtype=complex)
    temp=Constant['n2']**2
    for i in range(Constant['n_Tr']):
        kztrn[i,i]=np.sqrt(temp-kx[i,i]**2-ky[i,i]**2,dtype=complex)
    Constant['kztrn']=kztrn
    Trn_mask=np.abs(np.imag(np.diag(Constant['kztrn'])))<Constant['accuracy']
    Trn_set=Constant['mx'][Trn_mask]
    Trn_set_ind=np.where(Trn_mask)
    Constant['Trn_set']=Trn_set
    Constant['Trn_set_ind']=Trn_set_ind
    #==========================================================
    LAM,W=homogeneous_isotropic_matrix(1,1,kx,ky)
    temp=int(W.shape[0]/2)
    W0=W[:temp,:temp]
    V0=W[temp:,:temp]
    Constant['W0']=W0
    Constant['V0']=V0
    Constant['W']=W
    return Constant

def Compute(Constant,layers):
    kx=Constant['kx']
    ky=Constant['ky']
    temp=Constant['n_Tr']//2
    Ref_set_ind=Constant['Ref_set_ind']
    Trn_set_ind=Constant['Trn_set_ind']
    S_global=np.block(
        [[np.zeros((4*temp+2,4*temp+2),dtype=complex),np.eye(4*temp+2,dtype=complex)],
         [np.eye(4*temp+2,dtype=complex),np.zeros((4*temp+2,4*temp+2),dtype=complex)]])
    for i in layers[1:-1]:
        S=layer_mode(i,Constant,'FFT')
        S_global=Star(S_global,S)
    Ssub,Wsub,LAMsub=build_scatter_side(Constant['n2']**2,1,np.diag(kx),np.diag(ky),Constant['W'],transmission_side=True)
    Ssub=np.block([[Ssub[0],Ssub[1]],[Ssub[2],Ssub[3]]])
    Sref,Wref,LAMref=build_scatter_side(1,1,np.diag(kx),np.diag(ky),Constant['W'])
    Sref=np.block([[Sref[0],Sref[1]],[Sref[2],Sref[3]]])
    S_global=Star(S_global,Ssub)
    S_global=Star(Sref,S_global)
    R_effi,T_effi=calcEffi(Constant['p'],Constant,S_global)
    Constant['R_effi']=R_effi[Ref_set_ind]
    Constant['T_effi']=T_effi[Trn_set_ind]
    return Constant

def Slice(layers, grating, Constant):
    n = Constant['n']
    
    if grating.name != "Rectangular":
        layer0 = layers[0]
        layer_minus1=layers[-1]
        layer_new = [layer0]
        eps_bg=layers[0].n**2
        #============单层光栅情况====================================
        # 假设 grating 已经有 height_array 属性（如果没有，先生成理想高度并加粗糙度）
        if not hasattr(grating, 'height_array'):
            x, s = Generate_height_array(grating, grating.T, Constant['Nx'])
            if 'roughness_rms' in Constant:
                s = Add_roughness(s, grating.T, Constant['Nx'], 
                                  rms=Constant['roughness_rms'],
                                  corr_length=Constant['corr_length'],
                                  seed=Constant.get('seed', None))
            grating.height_array = s
        else:
            s = grating.height_array
            x = np.linspace(0, grating.T, len(s), endpoint=False)
        #===========材料堆叠=====================
        if 'stack' in Constant:
            stack=Constant['stack']
        else:
            n_mat=layers[1].n
            depth_max=Constant['depth_max']
            stack=[(n_mat,depth_max)]#单层,厚度足够大
        #==========垂直切片循环=================
        depth = Constant['depth_max'] / n   # 每层厚度
        #===========具体的切片操作==========================
        for i in range(n):
            z_low=i*depth
            z_high=z_low+depth
            eps_profile=np.zeros(len(x),dtype=complex)
            for ix in range(len(x)):
                s_ix=s[ix]
                #========该切片与结构的重叠区间[a,b]=======
                if z_low>=s_ix or z_high<=0.0:
                    eps=eps_bg
                else:
                    a=max(z_low,0.0)
                    b=min(z_high,s_ix)
                    frac_struct=(b-a)/depth#结构中材料占该切片厚度的比例
                    if b-a>0:
                        eps_struct=Average_eps_in_interval(a,b,stack)
                        eps=eps_bg*(1-frac_struct)+eps_struct*frac_struct
                    else:
                        eps=eps_bg
                eps_profile[ix]=eps
            layer=Layer(t=depth,epsilon=eps_profile)
            layer_new.append(layer)
        #==========添加基底等后续层
        layer_new.append(layer_minus1)
        return layer_new
    else:
        return layers  # 矩形光栅可以保持原样，或者也走统一流程

def Generate_height_array(grating, T, Nx):
    """
    T:光栅周期
    返回两个数组：
    x:一个周期内的离散x坐标(长度为Nx)
    s:每个x处材料-空气界面的z坐标(从光栅顶部算起，向下为正)
    """
    x=np.linspace(0, T, Nx, endpoint=False)  # 周期内均匀采样
    
    if grating.name == "Triangular":
        # 以三角槽为例，材料存在于 s(x) 以下
        # 假设三角形顶点在中心，底边占满整个周期
        # 则边界高度 s(x) = depth * 2 * |x - T/2| / T  （形成倒V形槽）
        half=T/2
        s=grating.depth*2*np.abs(x-half)/T
    elif grating.name == "Blazed":
        # 闪耀光栅：锯齿形轮廓，左低右高（或左高右低）
        s=grating.depth*(x/T)#0到depth线性变化，形成锯齿
    elif grating.name == "Sinusoidal":
        s=grating.depth*0.5*(1+np.sin(2*np.pi*x/T-np.pi/2))#调整相位使顶部/底部合理
    elif grating.name == "Rectangular":
        # 矩形光栅，直接按占空比生成0和depth的阶跃
        s = np.where(np.mod(x,T)<grating.fill_factor*T,0.0,grating.depth)
    else:
        raise ValueError("Unknown grating type")
    return x, s

def Add_roughness(s, T, Nx, rms, corr_length, seed=None):
    '''
    RMS=1.25*Ra,具有单位
    corr_length=0.05~0.3*T
    '''
    rng = np.random.default_rng(seed)
    # 生成带有一定空间相关性的随机扰动
    if corr_length is None or corr_length <= 0:
        rough = rng.normal(0, rms, Nx)
    else:
        # 使用傅里叶滤波生成高斯相关的粗糙度
        dx = T / Nx
        k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi   # 空间角频率
        S = np.exp(-(k * corr_length / 2.0) ** 2)  # 高斯功率谱
        S[0] = 0  # 去掉均值，保证平均高度不变
        amp = np.sqrt(S)
        phases = rng.uniform(0, 2*np.pi, Nx)
        z = amp * np.exp(1j * phases)
        rough = np.fft.ifft(z).real
        # 归一化到指定RMS
        rough = rough / np.std(rough) * rms
    return s + rough

def slice_from_height_array(x, s, T, z_i, z_i1):
    """
    根据高度数组 s 计算第 i 层的 fill_factor 和 offset。
    约定：材料存在于 z > s(x) 的区域。
    """
    # 材料在本层内的法向厚度（沿z方向）：
    # 若 s(x) < z_i   -> 整个切片都是材料，长度 = dz
    # 若 z_i < s(x) < z_i1 -> 材料从 s(x) 到 z_i1，长度 = z_i1 - s(x)
    # 若 s(x) >= z_i1 -> 本层无材料
    length = np.maximum(0, z_i1 - np.maximum(s, z_i))
    
    fill_factor = np.mean(length) / (z_i1 - z_i)
    
    if fill_factor > 0:
        # 计算材料区域的质心，用于确定offset
        x_norm = x / T          # 归一化到 [0,1)
        weights = length
        center = np.sum(x_norm * weights) / np.sum(weights)
        # 通常RCWA中offset定义为相对单元中心的偏移
        offset = center - 0.5
    else:
        offset = 0.0
    
    return fill_factor, offset

def Eps_profile_from_heights(x,heights,eps_list,z_low,z_high):
    '''
    heights:列表,每个元素是一条“界面高度”数组,自下而上排列。heights[j]表示第j层介质的上表面高度
    eps_list:列表
    '''
    Nx=len(x)
    dz=z_high-z_low
    eps_profile=np.zeros(Nx,dtype=np.complex128)
    if dz<=0:
        return eps_profile
    for ix in range(Nx):
        h_at_x=[h[ix] for h in heights]#该横向位置上的所有界面高度
        #收集落在当前切片内的界面高度
        bounds=[z_low,z_high]
        for hv in h_at_x:
            if z_low<hv<z_high:
                bounds.append(hv)
        bounds.sort()
        #对每个小区间,取中点判断它属于哪一层材料
        total_eps=0.0
        for k in range(len(bounds)-1):
            b1=bounds[k]
            b2=bounds[k+1]
            length=b2-b1
            z_mid=0.5*(b1+b2)
            #统计有多少个界面的高度<=z_mid,以此确定z_mid落在第几层材料
            idx=bisect_right(h_at_x,z_mid)
            total_eps+=eps_list[idx]*length
        eps_profile[ix]=total_eps/dz
    return eps_profile

def Average_eps_in_interval(z_low,z_high,stack):
    '''
    计算z从z_low到z_high之间(均在结构内部)的平均介电常数
    stack:[(n1,h1),(n2,h2),...],从基底表面(z=0)向上排列
    '''
    #===========构建层边界[0,h1,h1+h2,...]
    boundaries=[0.0]
    for n,h in stack:
        boundaries.append(boundaries[-1]+h)
    z=z_low
    total_eps=0.0
    while z<z_high:
        #======找到z所在的层索引
        idx=bisect_right(boundaries,z)-1
        #======该层上边界
        z_next=min(z_high,boundaries[idx+1])
        length=z_next-z
        #=====该层介电常数
        eps_i=stack[idx][0]**2
        total_eps+=eps_i*length
        z=z_next
    return total_eps/(z_high-z_low)

#============仿真设备层==============================
layers=[
    Layer(n=1,t=1*1e-6),#上方空气层
    Layer(n=1.4482+7.5367j,t=2*1e-6),#光栅层
    Layer(n=1.4482+7.5367j,t=2*1e-6),
    Layer(n=1.4482+7.5367j,t=4*1e-6),#基底层
    ]
grating=Sinusoidal(4*1e-6,1,layers[-2].t)
# grating=Triangular(4*1e-6,36,1)
# grating=Blazed(T=4*1e-6,angle=30,fill_factor=1,n=1)
#====================================================
#从左侧入射定义为-，衍射光在0级光左侧为负，右侧为正
#===============平常情况=============
Constant=Set_Polarization(thetai=0,phi=0,wavelength=632.8*1e-9,pTE=1,pTM=0,m=40,Nx=2**10,accuracy=1e-9,
                        grating=grating,n=50,layers=layers,Rough=True)
#==============================================增加粗糙度功能=================================================
Constant['roughness_rms']=1*1e-7
Constant['corr_length']=0.02*grating.T
Constant['seed']=648
#============================================================================================================
layers=Slice(layers,grating,Constant)
Constant=Compute(Constant,layers)
#=========打印输出
start_order=Constant['Ref_set'][0]
for order,efficiency in enumerate(Constant['R_effi']):
    print(f"{order+start_order}:{efficiency:.4f}")
# print(Constant['R_effi'])
print(f"Sum:{sum(Constant['R_effi'])}")
# Plot_Effi(Constant,[],[])
#========================================================
