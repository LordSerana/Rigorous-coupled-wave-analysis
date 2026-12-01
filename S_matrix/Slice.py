import numpy as np
import sys
sys.path.append('E:/Project/python')
from S_matrix.Layer import Layer
from S_matrix.Generate_height_array import Generate_height_array
from S_matrix.Add_roughness import Add_roughness
from S_matrix.Slice_from_height_array import slice_from_height_array
from bisect import bisect_right
#=======切片算法
def Average_eps_in_interval(z_low,z_high,stack):
    '''
    计算z从z_low到z_high之间(均在结构内部)的平均介电常数
    stack:[(n1,h1),(n2,h2),...],从基底表面(z=0)向上排列
    '''
    #===========构建层边界[0,h1,h1+h2,...]
    boundaries=[0.0]
    for n,h in stack:
        boundaries.append(boundaries[-1]+h)
    total_height=boundaries[-1]
    z=z_low
    total_eps=0.0
    while z<z_high:
        #=====防止浮点数误差导致z越过总高度
        if z>=total_height:
            break
        #======找到z所在的层索引
        idx=bisect_right(boundaries,z)-1
        #=====若z正好在顶层边界上,idx可能指向最后一个元素,此时强制将其调整为倒数第二层(即最后一层内部)
        if idx>=len(boundaries)-1:
            idx=len(boundaries)-2
        #======该层上边界
        z_next=min(z_high,boundaries[idx+1])
        length=z_next-z
        #=====该层介电常数
        eps_i=stack[idx][0]**2
        total_eps+=eps_i*length
        z=z_next
    return total_eps/(z_high-z_low)

def Slice(layers,grating,Constant,type='Volume_equal'):
    '''
    n:切片数
    layers:传进仿真层,对中间层进行切片,并返回新的layers函数
    n_extra参数应该只是上一版本掺入粗糙度参数的中间产物,应该可以去掉了
    type:提供可供选择的切片选项。Volume_equal为等体积法,easy为简单切片法.仅供不含粗糙度功能的结构使用
    '''
    n=Constant['n']
    if Constant['Rough']==False:
        if grating.name!="Rectangular":
            origin_FillFactor=layers[1].fill_factor
            offset=layers[1].offset
            depth=Constant['depth_max']/Constant['n']#切片层的平均厚度
            layer0=layers[0]
            layer_new=[]
            layer_new.append(layer0)
            Refrac_idx=layers[1].n
            if grating.name=="Blazed":
                #=============具体来说,实现效果为将堆叠结构重整为左边对齐的闪耀光栅结构
                for i in range(n):
                    if type=='Volume_equal':
                        fill_factor=(2*i+1)/2/n*origin_FillFactor
                    elif type=='easy':
                        fill_factor=i/n*origin_FillFactor
                    offset=fill_factor/2-origin_FillFactor/2
                    layer=Layer(n=Refrac_idx,t=depth,fill_factor=fill_factor,offset=offset)
                    layer_new.append(layer)
                for i in layers[2:]:
                    layer_new.append(i)
                return layer_new
            elif grating.name=="Triangular":
                for i in range(n):
                    if type=='Volume_equal':
                        fill_factor=(2*i+1)/2/n*origin_FillFactor
                    elif type=='easy':
                        fill_factor=i/n*origin_FillFactor
                    offset=0#取0/-0.5都行,即翻转结构
                    layer=Layer(n=Refrac_idx,t=depth,fill_factor=fill_factor,offset=offset)
                    layer_new.append(layer)
                for i in layers[2:]:
                    layer_new.append(i)
                return layer_new
            elif grating.name=="Sinusoidal":
                if type=='Volume_equal':
                    for i in range(n):
                        z1=i*depth
                        z2=(i+1)*depth
                        #=========防止浮点数计算溢出
                        if z2>grating.depth:
                            z2=grating.depth
                        V=grating.Volume(z1,z2)
                        avg_fillfactor=V/depth/grating.T
                        layer=Layer(n=Refrac_idx,t=depth,fill_factor=avg_fillfactor,offset=0)
                        layer_new.append(layer)
                    for i in layers[2:]:
                        layer_new.append(i)
                elif type=='easy':
                    z=(i+1)*depth
                    if z>grating.depth:
                        z=grating.depth
                    width=grating.Width_at_z(z)
                    avg_fillfactor=width/grating.T
                return layer_new
        else:
            return layers
    else:
        '''
        包含粗糙度的切片情况
        '''
        # 假设 grating 已经有 height_array 属性（如果没有，先生成理想高度并加粗糙度）
        if not hasattr(grating, 'height_array'):
            x, s = Generate_height_array(grating, grating.T, Constant['Nx'])
            grating.height_array=s
            s = Add_roughness(s, grating.T, Constant['Nx'], 
                            rms=Constant['roughness_rms'],
                            corr_length=Constant['corr_length'],
                            seed=Constant.get('seed', None))
            grating.rough = s
        else:
            s = grating.height_array
            x = np.linspace(0, grating.T, len(s), endpoint=False)
            s = Add_roughness(s, grating.T, Constant['Nx'], 
                            rms=Constant['roughness_rms'],
                            corr_length=Constant['corr_length'],
                            seed=Constant.get('seed', None))
            grating.rough=s
        #===========材料堆叠=====================
        if 'stack' in Constant:
            stack=Constant['stack']
        else:
            n_mat=layers[1].n
            depth_max=max(s)
            stack=[(n_mat,depth_max)]#单层,厚度足够大
        layer0 = layers[0]
        layer_minus1=layers[-1]
        layer_new = [layer0]
        eps_bg=layers[0].n**2
        max_depth=max(s)
        if max_depth<=0:
            #====没有结构,直接返回原始layers或仅添加背景层
            return layers
        depth =max(s)/ n   # 每层厚度
        #===========具体的切片操作==========================
        for i in range(n):
            #从顶部开始往下切片
            z_high=max(s)-i*depth
            z_low=z_high-depth
            #=====防止浮点数溢出导致z_low<0
            if z_low<0:
                z_low=0.0
            if z_high<0:
                z_high=0.0
            if z_low>z_high:
                z_low=z_high
            #初始化为背景介电常数,避免残留0
            eps_profile=np.full(len(x),eps_bg,dtype=complex)
            for ix in range(len(x)):
                s_ix=s[ix]
                #========该切片与结构的重叠区间[a,b]=======
                if z_low>=s_ix or z_high<=0.0:
                    #=====完全在结构之外,已经是背景
                    continue
                #====计算重叠区间[a,b]
                a=max(z_low,0.0)
                b=min(z_high,s_ix)
                #=====预防浮点数误差导致b<a
                if b<=a:
                    continue
                frac_struct=(b-a)/depth#结构中材料占该切片厚度的比例
                if frac_struct>0:
                    #====可能的浮点数误差略大于1,裁剪到[0,1]
                    frac_struct=min(frac_struct,1.0)
                    #====计算结构的平均介电常数
                    try:
                        eps_struct=Average_eps_in_interval(a,b,stack)
                    except Exception:
                        eps_struct=eps_bg#====出错时退化为背景
                    #====若eps_struct非法(nan/inf/0等),也退化为背景
                    if eps_struct is None or not np.isfinite(eps_struct) or eps_struct==0:
                        eps_struct=eps_bg
                    eps=eps_bg*(1-frac_struct)+eps_struct*frac_struct
                else:
                    eps=eps_bg
                #=====最后检查eps的合法性
                if not np.isfinite(eps) or eps==0:
                    eps=eps_bg
                eps_profile[ix]=eps
            layer=Layer(t=depth,epsilon=eps_profile)
            layer_new.append(layer)
        #==========添加基底等后续层
        layer_new.append(layer_minus1)
        return layer_new
    