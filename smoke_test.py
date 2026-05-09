import pandas as pd
import numpy as np
import sklearn
import shap
import matplotlib
import yaml
import sys

def smoke_test():
    print("Python version:", sys.version)
    print("Pandas version:", pd.__version__)
    print("NumPy version:", np.__version__)
    print("Scikit-learn version:", sklearn.__version__)
    print("SHAP version:", shap.__version__)
    print("YAML version:", yaml.__version__)
    print("\nAll imports successful!")

if __name__ == "__main__":
    smoke_test()
