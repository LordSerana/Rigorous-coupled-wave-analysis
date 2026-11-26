import numpy as np
from Set_polarization import Set_Polarization
from Layer import Layer
from Compute import Compute
from Slice import Slice
from Grating import Triangular
import matplotlib.pyplot as plt
from openpyxl import load_workbook

plt.rcParams['font.sans-serif']=['SimHei']
plt.rcParams['axes.unicode_minus']=False#解决plt画图中文乱码问题
#=============================设定仿真设备层=========================
layers=[
    Layer(n=1,t=1*1e-6),
    Layer(n=1.4482+7.5367j,t=1.1547*1e-6,fill_factor=1),
    Layer(n=1.4482+7.5367j,t=4*1e-6)
    ]
#=============================设定仿真常数================================
grating=Triangular(T=4*1e-6,base_angle=30,fill_factor=1)
Constant=Set_Polarization(thetai=0,phi=0,wavelength=632.8*1e-9,pTE=1,pTM=0,
                          m=50,Nx=2**10,accuracy=1e-9,grating=grating,n=15,layers=layers,Rough=True)
#===============粗糙度参数=====================
'''
如果Rough参数为True需要进行赋值
'''
Constant['roughness_rms']=1*1e-7
Constant['corr_length']=0.02*grating.T
Constant['seed']=648
########################数据的输出######################################
layers=Slice(layers=layers,grating=grating,Constant=Constant)
# x=np.linspace(0,grating.T,1024,endpoint=False)
# plt.plot(x,grating.rough)
# plt.show()
Constant=Compute(Constant=Constant,layers=layers)
R_effi=Constant['R_effi']
#=========打印输出
start_order=Constant['Ref_set'][0]
for order,efficiency in enumerate(Constant['R_effi']):
    print(f"{order+start_order}:{efficiency:.4f}")
# print(Constant['R_effi'])
print(f"Sum:{sum(Constant['R_effi'])}")
# Plot_Effi(Constant,[],[])
#========================================================
# file_path='C:/Users/123/Desktop/仿真对比数据.xlsx'
# wb=load_workbook(file_path)
# ws=wb.active
# start_row=2
# for wavelength in range(300,701,1):
#     Constant=Set_Polarization(thetai,phi,wavelength*1e-9,0,1,Constant)
#     Constant=Compute(Constant,layers,False)
#     R_effi=Constant['R_effi']
#     temp=np.where(Constant['real_set']==0)[0][0]#0级光在R_effi中的位置
#     R0=R_effi[temp]
#     R1=R_effi[temp+1]
#     ws[f'D{start_row}']=R0
#     ws[f'E{start_row}']=R1
#     start_row+=1
# wb.save(file_path)