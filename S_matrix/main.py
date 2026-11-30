import numpy as np
from Set_polarization import Set_Polarization
from Layer import Layer
from Compute import Compute
from Slice import Slice
from Grating import Triangular
import matplotlib.pyplot as plt
from Write_to_excel import Write_to_excel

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
Constant['roughness_rms']=3*1e-8
Constant['corr_length']=0.02*grating.T
Constant['seed']=648
#=============数据的输出
layers=Slice(layers=layers,grating=grating,Constant=Constant)
x=np.linspace(0,grating.T,1024,endpoint=False)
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
#=====写入excel表格======
data1=grating.height_array
data2=grating.rough
data3=x
file_path='C:/Users/123/Desktop/含粗糙度的三角光栅表面轮廓.xlsx'
Write_to_excel(file_path=file_path,start_row=2,start_col=1,data=data1)
Write_to_excel(file_path=file_path,start_row=2,start_col=2,data=data2)
Write_to_excel(file_path=file_path,start_row=1,start_col=3,data=data3)
print("数据写入完成!")