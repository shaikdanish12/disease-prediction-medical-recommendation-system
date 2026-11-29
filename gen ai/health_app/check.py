import pandas as pd
df = pd.read_csv('datasets/Training.csv')
fever_syms = [c for c in df.columns if 'fever' in c.lower()]
print(fever_syms)