import pandas as pd
x = pd.ExcelFile('model/performance.xlsx')
print('工作表:', x.sheet_names)
for s in x.sheet_names:
    df = x.parse(s, header=None)
    print('\n===== %s (%d 行 x %d 列) =====' % (s, len(df), df.shape[1]))
    print(df.to_string(max_rows=40))
