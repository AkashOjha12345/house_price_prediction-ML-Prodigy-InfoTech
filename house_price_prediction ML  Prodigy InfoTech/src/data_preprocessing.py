import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    # Select required features
    df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath', 'SalePrice']]

    # Drop missing values
    df = df.dropna()

    X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath']]
    y = df['SalePrice']

    return X, y