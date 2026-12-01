import numpy as np
from Set_polarization import Set_Polarization
from Layer import Layer
from Compute import Compute
from Slice import Slice
from Grating import Triangular
import matplotlib.pyplot as plt
from Write_to_excel import Write_to_excel
import copy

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
Constant['roughness_rms']=4*1e-8
Constant['corr_length']=0.02*grating.T
Constant['seed']=648
#=============数据的输出
#====观测轮廓表面
# x=np.linspace(0,grating.T,1024,endpoint=False)
# plt.plot(x,grating.rough)
# plt.show()
orders=[-6,-5,-4,-3,-2,-1,0]
data={order:[] for order in orders}
for i in range(133,400):
    Constant['roughness_rms']=i*1e-9
    current_layers=copy.deepcopy(layers)
    current_layers=Slice(layers=current_layers,grating=grating,Constant=Constant)
    Constant=Compute(Constant=Constant,layers=current_layers)
    R_effi=Constant['R_effi']
    for idx,order in enumerate(orders):
        data[order].append(R_effi[idx])
#=========打印输出
# start_order=Constant['Ref_set'][0]
# for order,efficiency in enumerate(Constant['R_effi']):
#     print(f"{order+start_order}:{efficiency:.4f}")
# print(f"Sum:{sum(Constant['R_effi'])}")
#=====写入excel表格======
file_path='C:/Users/123/Desktop/含粗糙度的三角光栅各级次扫描数据.xlsx'
for col,ordre in enumerate(orders,start=1):
    Write_to_excel(file_path=file_path,start_row=2,start_col=col,data=data[order],title=f'R{order}')
print("数据写入完成!")