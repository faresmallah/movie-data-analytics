import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def load_data(filepath: str):
    df = pd.read_csv(filepath, encoding='latin-1')
    return df

def preprocess_numeric(df):
    numeric_columns = [
        'Adjusted Gross ($mill)', 'Budget ($mill)', 'Gross ($mill)',
        'IMDb Rating', 'MovieLens Rating', 'Runtime (min)', 'US ($mill)'
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    return df, numeric_columns

def apply_standard_scaler(df, numeric_columns):
    scaler = StandardScaler()
    df_standardized = pd.DataFrame(
        scaler.fit_transform(df[numeric_columns]),
        columns=numeric_columns
    )
    return df_standardized

def apply_minmax_scaler(df, numeric_columns):
    scaler = MinMaxScaler()
    df_minmax = pd.DataFrame(
        scaler.fit_transform(df[numeric_columns]),
        columns=numeric_columns
    )
    return df_minmax
