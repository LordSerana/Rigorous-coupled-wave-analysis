from openpyxl import load_workbook,Workbook
import os

def Write_to_excel(file_path,start_row,start_col,data,title=None):
    '''
    file_path:str--文件路径
    start_row:int--开始的行
    start_col:int--开始的列
    data:list/list of lists/numpy.ndarray--待写入的数据
    title:str/None --可选,写入第一行
    说明:
    -一维数据按一列写入
    -二位数据按多列写入
    -若文件不存在,自动创建新工作簿
    '''
    #=====加载已有工作簿或新建
    if os.path.exists(file_path):
        wb=load_workbook(file_path)
        ws=wb.active
    else:
        wb=Workbook()
        ws=wb.active
    #=====写入标题
    if title is not None:
        ws.cell(row=1,column=start_col,value=title)
    #=====若是Numpy数组,转为列表方便处理
    if hasattr(data,'tolist'):
        data=data.tolist()
    #=====标量直接写入单个单元格
    if not isinstance(data,(list,tuple)):
        ws.cell(row=start_row,column=start_col,value=data)
    else:
        #=====空列表不做任何操作
        if len(data)==0:
            pass
        #=====一维列表(元素不是列表/元组)→写入一列
        elif not isinstance(data[0],(list,tuple)):
            for i,value in enumerate(data):
                ws.cell(row=start_row+i,column=start_col,value=value)
        #=====二维列表→逐行写入
        else:
            #=====计算最大列数(兼容每行长度不一致的情况)
            max_cols=max(len(row) for row in data)
            for col_offset,row in range(max_cols):
                for row_offset,row in enumerate(data):
                    #=====跳过长度不足的行
                    if col_offset<len(row):
                        ws.cell(row=start_row+row_offset,column=start_col+col_offset,value=row[col_offset])
    #=====保存文件
    wb.save(file_path)
