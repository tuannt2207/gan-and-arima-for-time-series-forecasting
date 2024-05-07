from dataclasses import dataclass
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from pickle import dump
import numpy as np
import pandas as pd


@dataclass
class DataProcessor:

    def preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the input data by handling missing values, converting object data types to datetime, and resampling the index to daily frequency.

        Parameters
        ----------
        data : pd.DataFrame
            The input data to preprocess.

        Returns
        -------
        pd.DataFrame
            The preprocessed data.
        """
        for column in data.columns:
            if data[column].dtype == "object":
                try:
                    data[column] = pd.to_datetime(data[column])
                    data.set_index(column, inplace=True)
                    data.index = data.index.asfreq("D")
                except:
                    continue
        data.ffill(inplace=True)
        data.sort_index(inplace=True)

        return data

    def preprocess_data(self, data):
        """
        Preprocess the input data by handling missing values, converting object data types to datetime, and resampling the index to daily frequency.

        Parameters
        ----------
        data : pd.DataFrame
            The input data to preprocess.

        Returns
        -------
        pd.DataFrame
            The preprocessed data.
        """

        for column in data.columns:
            if data[column].dtype == "object":
                try:
                    data[column] = pd.to_datetime(data[column])
                    data.set_index(column, inplace=True)
                    data.index = data.index.asfreq("D")
                except:
                    continue
        data.ffill(inplace=True)
        data.sort_index(inplace=True)

        return data

    def clean_data(self, data, colName):
        return data

    def split_train_test(self, data, split_ratio=0.8):
        """
        Splits the input data into training and testing sets.

        Parameters
        ----------
        data : pd.DataFrame
            The input data to split.
        split_ratio : float, optional
            The ratio of training data to testing data, by default 0.8
        Returns
        -------
        tuple
            A tuple containing the training data and testing data.
        """
        train_size = round(len(data) * split_ratio)
        data_train = data[0:train_size]
        data_test = data[train_size:]

        return data_train, data_test

    def create_sequences(self, data, sequence_length):
        """
        Parameters
        ----------
        data : np.ndarray
            The input data.
        sequence_length : int
            The length of the sequence.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            A tuple containing the input sequences and the output sequences.
        """
        X, y = [], []
        for i in range(len(data) - sequence_length):
            X.append(data[i : i + sequence_length])
            y.append(data[i + sequence_length])
        return np.array(X), np.array(y)

    def normalize_data(self, data):
        """
        Normalizes the input data using MinMaxScaler.

        Parameters
        ----------
        data : np.ndarray
            The input data to normalize.

        Returns
        -------
        Tuple[np.ndarray, MinMaxScaler]
            A tuple containing the normalized data and the MinMaxScaler object used for normalization.
        """
        data = np.array(data).reshape(-1, 1)
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(data)
        data_scaled = data_scaled.flatten().tolist()

        return data_scaled, scaler
    
    def denormalize_data(self, normalized_data, scaler):
        normalized_data = np.array(normalized_data)
        normalized_data = normalized_data.reshape(-1, 1)
        denormalized_data = scaler.inverse_transform(normalized_data)
        denormalized_data = denormalized_data.flatten().tolist()
        
        return denormalized_data

    def get_index(self, data, split_ratio, input_dim):
        train_size = round(len(data) * split_ratio)

        train_index = data.iloc[0:train_size].index
        test_index = data.iloc[train_size + input_dim :].index

        return train_index, test_index
    
    def standard_data(self, data):
        data = np.array(data).reshape(-1, 1)
        scaler = StandardScaler()
        data = scaler.fit_transform(data)
        data = data.flatten().tolist()
        
        return data, scaler
