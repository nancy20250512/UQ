import numpy as np
import os
import pandas as pd

#_______________________________________________

num = 49

#Simulation_3d = np.zeros((21976+50014-42796,6,9)) 

Simulation_3d = np.zeros((234814,5,49))


#_______________________________________________

lines_to_delete = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 162772, 162773, 162774, 162775, 162776, 162777]
for j in range(len(lines_to_delete)):
    lines_to_delete[j] = lines_to_delete[j] - 1



#num = num + 1

for i in range(0, num): 
    path = r"C:\Users\Administrator\Desktop\dat\GL2\AJP_" + str(i+1) + ".dat"

    with open(path, 'r') as file:
        lines = file.readlines()
        for line_index in sorted(lines_to_delete, reverse=True):
            if 0 <= line_index < len(lines):
                del lines[line_index]
                
    # Parse lines and create DataFrame
    data = [line.split() for line in lines]
    df = pd.DataFrame(data)
    
    Simulation_3d[0:234832, 0:5,i]=df
    
   
    
# Save DataFrame to Excel
    pathsave = r"C:\Users\Administrator\Desktop\dat\GL2\AJP_" + str(i+1) + ".xlsx"
    df.to_excel(pathsave, index=False, header=False) 
print('转换完成') 


