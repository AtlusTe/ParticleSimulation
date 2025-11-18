import numpy as np
import pandas as pd

data = np.load('trapped_swimmer_data_N62.npy')
print("Full shape:", data.shape)

# Convert a few rows to DataFrame for readability
df = pd.DataFrame(data[:5])   # first 5 snapshots
print(df.head())

# Optional: open interactive table in VS Code
# (works if you have the Jupyter or Data Viewer extension)
df.head(20)
