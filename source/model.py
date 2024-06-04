from pmdarima.arima import auto_arima
import statsmodels.api as sm
import pmdarima as pm
import os
import time
import pickle
import warnings
import numpy as np
import pandas as pd
from tqdm import tqdm
from pickle import load
import tensorflow as tf
import plotly.graph_objs as go
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras import Sequential
from statsmodels.tsa.arima_model import ARIMA
from tensorflow.keras.layers import SimpleRNN, GRU, LSTM, Bidirectional, Dense, Flatten, Conv1D, BatchNormalization, LeakyReLU, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
warnings.filterwarnings("ignore")
from data import DataProcessor
from visualization import display_best_info

class Model:
    def __init__(self, train=None, test=None, val=None, sequence_length=None):
        if train != None:
            dataProcessor = DataProcessor()
            self.X_train, self.y_train = dataProcessor.create_sequences(train, sequence_length)
            self.X_test, self.y_test = dataProcessor.create_sequences(test, sequence_length)
            self.X_val, self.y_val = dataProcessor.create_sequences(val, sequence_length)
    
    def RNN_Model(self, data_name, input_dim=10, output_dim=1, feature_size=1, epochs=50, batch_size=32, activation='relu', learning_rate=0.0001) -> tf.keras.models.Model:
        model = Sequential()
        model.add(SimpleRNN(units=128, return_sequences=True, input_shape=(input_dim, feature_size), activation=activation))
        model.add(SimpleRNN(units=64, activation=activation))
        model.add(Dense(32, activation=activation))
        model.add(Dense(units=output_dim))
        model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')

        # Sử dụng ModelCheckpoint để lưu lại mô hình tại điểm dừng tốt nhất
        checkpoint = ModelCheckpoint(f'./model/RNN_Model_{data_name}.h5', save_best_only=True)

        # Đào tạo mô hình với các callbacks
        history = model.fit(self.X_train, self.y_train, epochs=epochs, batch_size=batch_size, validation_data=(self.X_test, self.y_test),
                verbose=2, shuffle=False, callbacks=[checkpoint])
        
        # Lấy số epoch tốt nhất
        loss = history.history['loss']
        best_epoch = loss.index(min(loss))
        return model, best_epoch
    
    def LSTM_Model(self, data_name, input_dim=10, output_dim=1, feature_size=1, epochs=50, batch_size=32, activation='relu', learning_rate=0.0001) -> tf.keras.models.Model:
        model = Sequential()
        model.add(LSTM(units=128, return_sequences=True, input_shape=(input_dim, feature_size), activation=activation))
        model.add(LSTM(units=64, activation=activation))
        model.add(Dense(32, activation=activation))
        model.add(Dense(units=output_dim))
        model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')

        # Sử dụng ModelCheckpoint để lưu lại mô hình tại điểm dừng tốt nhất
        checkpoint = ModelCheckpoint(f'./model/LSTM_Model_{data_name}.h5', save_best_only=True)

        # Đào tạo mô hình với các callbacks
        history = model.fit(self.X_train, self.y_train, epochs=epochs, batch_size=batch_size, validation_data=(self.X_test, self.y_test),
                verbose=2, shuffle=False, callbacks=[checkpoint])

        # Lấy số epoch tốt nhất từ callback EarlyStopping
        loss = history.history['loss']
        best_epoch = loss.index(min(loss))

        return model, best_epoch + 1

    def GRU_Model(self, data_name, input_dim = 10, output_dim = 1, feature_size = 1, epochs = 50, batch_size = 32, activation = 'relu', learning_rate = 0.0001) -> tf.keras.models.Model:
        model = Sequential()
        model.add(GRU(units=128, return_sequences=True, input_shape=(input_dim, feature_size), activation=activation))
        model.add(GRU(units=64, input_shape=(input_dim, feature_size), activation=activation))
        model.add(Dense(32))
        model.add(Dense(units=output_dim))
        model.compile(optimizer=Adam(lr=learning_rate), loss='mse')

        # Sử dụng ModelCheckpoint để lưu lại mô hình tại điểm dừng tốt nhất
        checkpoint = ModelCheckpoint(f'./model/GRU_Model_{data_name}.h5', save_best_only=True)

        # Đào tạo mô hình với các callbacks
        history = model.fit(self.X_train, self.y_train, epochs=epochs, batch_size=batch_size, validation_data=(self.X_test, self.y_test),
                verbose=2, shuffle=False, callbacks=[ checkpoint])

        # Lấy số epoch tốt nhất từ callback EarlyStopping
        loss = history.history['loss']
        best_epoch = loss.index(min(loss))

        return model, best_epoch 

    def FFNN_Model(self, data_name, input_dim = 10, output_dim = 1, feature_size = 1, epochs = 50, batch_size = 32, activation = 'relu', learning_rate = 0.0001) -> tf.keras.models.Model:
        model = Sequential()
        model.add(Dense(units=128, input_shape=(input_dim, feature_size), activation=activation))
        model.add(Dense(units=64, activation=activation))
        model.add(Dense(32, activation=activation))
        model.add(Dense(units=output_dim))
        model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')

        # Sử dụng ModelCheckpoint để lưu lại mô hình tại điểm dừng tốt nhất
        checkpoint = ModelCheckpoint(f'./model/FFNN_Model_{data_name}.h5', save_best_only=True)

        # Đào tạo mô hình với các callbacks
        history = model.fit(self.X_train, self.y_train, epochs=epochs, batch_size=batch_size, validation_data=(self.X_test, self.y_test),
                verbose=2, shuffle=False, callbacks=[checkpoint])

        
        loss = history.history['loss']
        best_epoch = loss.index(min(loss))

        return model, best_epoch
    
    def RNN_Model_Optimizer(self, input_dim=10, output_dim=1, feature_size=1, epochs=50, batch_size=32, activation='relu', learning_rate=0.0001) -> tf.keras.models.Model:
        model = Sequential()
        model.add(SimpleRNN(units=128, return_sequences=True, input_shape=(input_dim, feature_size), activation=activation))
        model.add(SimpleRNN(units=64, activation=activation))
        model.add(Dense(32, activation=activation))
        model.add(Dense(units=output_dim))
        model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')

        return model
    
    def make_generator_model(self, input_dim, output_dim, model_type) -> tf.keras.models.Model:
        """
        Creates a generator model with the specified input and output dimensions.

        Parameters
        ----------
        input_dim : int
            The input dimension of the generator model.
        output_dim : int
            The output dimension of the generator model.

        Returns
        -------
        tf.keras.models.Model
            The generator model.

        """
        model = Sequential()

        if model_type == 'LSTM':
            model.add(LSTM(units=1024, return_sequences=True, input_shape=(input_dim, 1), recurrent_dropout=0.2))
            model.add(LSTM(units=512, return_sequences=True, recurrent_dropout=0.2))
            model.add(LSTM(units=256, recurrent_dropout=0.2))
        elif model_type == 'BiLSTM':
            model.add(Bidirectional(LSTM(units=1024, return_sequences=True, recurrent_dropout=0.2), input_shape=(input_dim, feature_size)))
            model.add(Bidirectional(LSTM(units=512, return_sequences=True, recurrent_dropout=0.2)))
            model.add(Bidirectional(LSTM(units=256, recurrent_dropout=0.2)))
        elif model_type == 'RNN':
            model.add(SimpleRNN(units=1024, return_sequences=True, input_shape=(input_dim, 1), recurrent_dropout=0.2))
            model.add(SimpleRNN(units=512, return_sequences=True, recurrent_dropout=0.2))
            model.add(SimpleRNN(units=256, recurrent_dropout=0.2))
        elif model_type == 'FFNN':
            model.add(Flatten())
            model.add(Dense(1024, input_shape=(input_dim, 1), activation='relu'))
            model.add(Dense(512, activation='relu'))
            model.add(Dense(256, activation='relu'))
        elif model_type == 'GRU':
            model.add(GRU(units=1024, return_sequences=True, input_shape=(input_dim, 1), recurrent_dropout=0.2))
            model.add(GRU(units=512, return_sequences=True, recurrent_dropout=0.2))
            model.add(GRU(units=256, recurrent_dropout=0.2))
        else:
            raise ValueError("Invalid model_type. Choose from 'GRU', 'LSTM', 'BiLSTM', 'RNN', or 'FFNN'.")

        model.add(Dense(128))
        model.add(Dense(64))
        model.add(Dense(32))
        model.add(Dense(8))
        model.add(Dense(units=output_dim, activation="tanh"))
        return model
    
    def make_discriminator_model(self, input_dim, model_type):    
        """
        Creates a discriminator model with the specified input dimension.

        Parameters
        ----------
        input_dim : int
            The input dimension of the discriminator model.

        Returns
        -------
        tf.keras.models.Model
            The discriminator model.

        """
        model = tf.keras.Sequential()

        if model_type == 'LSTM':
            model.add(LSTM(32, input_shape=(input_dim + 1, 1), return_sequences=True))
            model.add(LSTM(64, return_sequences=True))
            model.add(LSTM(128, return_sequences=True))
        elif model_type == 'BiLSTM':
            model.add(Bidirectional(LSTM(32, input_shape=(input_dim + 1, 1), return_sequences=True)))
            model.add(Bidirectional(LSTM(64, return_sequences=True)))
            model.add(Bidirectional(LSTM(128, return_sequences=True)))
        elif model_type == 'GRU':
            model.add(GRU(32, input_shape=(input_dim + 1, 1), return_sequences=True))
            model.add(GRU(64, return_sequences=True))
            model.add(GRU(128, return_sequences=True))
        elif model_type == 'RNN':
            model.add(SimpleRNN(32, input_shape=(input_dim + 1, 1), return_sequences=True))
            model.add(SimpleRNN(64, return_sequences=True))
            model.add(SimpleRNN(128, return_sequences=True))
        elif model_type == 'FFNN':
            model.add(Dense(32, input_shape=(input_dim + 1, 1), activation='relu'))
            model.add(Dense(64, activation='relu'))
            model.add(Dense(128, activation='relu'))
        else:
            raise ValueError("Unsupported model type")

         
        model.add(Dense(220, use_bias=False, activation='relu'))
        model.add(Dense(1, activation='tanh'))

        return model
    
    def GAN_Model(self, data_name, input_dim=10, output_dim=1, feature_size=1, epochs=50, batch_size=32, activation='relu', learning_rate=0.0001, type_generator = 'GRU', type_discriminator = 'RNN', optimize = False):
        opt = {"lr": learning_rate, "epoch": epochs, 'bs': batch_size}
        generator = self.make_generator_model(input_dim, output_dim, type_generator)
        discriminator = self.make_discriminator_model(input_dim, type_discriminator)

        y_train = np.reshape(self.y_train, (self.y_train.shape[0],1))
        yc = np.reshape(self.X_train, (self.X_train.shape[0], self.X_train.shape[1], 1))

        if optimize == False:
            gan = GAN(generator, discriminator, opt)
            best_model, best_loss ,best_epoch = gan.train(self.X_train, y_train, yc, opt, self.X_val, self.y_val, type_generator, type_discriminator, data_name)
            return best_model ,best_epoch
        else:
            best_model, best_epoch, best_lr, best_bs = GAN.grid_search_gan(self.X_train, y_train, yc, generator, discriminator, self.X_val, self.y_val, type_generator, type_discriminator, data_name)
            print("best_epoch: ", best_epoch," best_lr: ", best_lr," best_bs: ", best_bs)
            display_best_info(best_epoch, best_lr, best_bs)
            return best_model, best_epoch, best_lr, best_bs
    
    def testing_model(self, model, test, sequence_length, model_name):
        """
            Predicts the values of a model for a given set of input data.
        
            Parameters:
            model (tf.keras.models.Model): The model to use for prediction.
            X_test (np.ndarray): The input data for which to make predictions.
        
            Returns:
            np.ndarray: The predicted values for the input data.
        """

        _dataProcessor = DataProcessor()
        X_test, y_test = _dataProcessor.create_sequences(test, sequence_length)

        predictions = model.predict(X_test)
        if(model_name == "FFNN"):
            predictions = predictions[:, -1, :]

        return predictions
    
    def evaluate_forecast(self, true_values, predicted_values):
        """
        Calculates the Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), Mean Absolute Percentage Error (MAPE), and Cross-Validated Root Mean Squared Error (CV-RMSE) between a list of true values and a list of predicted values.

        Parameters:
        true_values (list): A list of true values.
        predicted_values (list): A list of predicted values.

        Returns:
        mae (float): The Mean Absolute Error.
        rmse (float): The Root Mean Squared Error.
        mape (float): The Mean Absolute Percentage Error.
        cv_rmse (float): The Cross-Validated Root Mean Squared Error.
        """
        mae = np.mean(np.abs(np.array(true_values) - np.array(predicted_values)))
        rmse = np.sqrt(np.mean((np.array(true_values) - np.array(predicted_values))**2))
        mape = np.mean(np.abs((np.array(true_values) - np.array(predicted_values)) / np.array(true_values))) * 100
        cv_rmse = np.std(np.array(true_values) - np.array(predicted_values)) / np.mean(np.array(true_values)) * 100
        
        return mae, rmse, mape, cv_rmse

    
class ArimaModel:
    """
    A class for building and testing ARIMA models.

    Parameters
    ----------
    training_data : array-like
        The time series data used to train the ARIMA model.

    Attributes
    ----------
    model : statsmodels.tsa.arima.ARIMA
        The ARIMA model fit to the training data.

    Methods
    -------
    ArimaModel(training_data)
        Fits an ARIMA model to the training data.

    TestArimaModel(test, training_data, p, d, q)
        Tests the ARIMA model on the test data and returns the errors and predictions.

    """
    def ArimaModel (self, training_data):
        """
        Fits an ARIMA model to the training data.

        Parameters
        ----------
        training_data : array-like
            The time series data used to train the ARIMA model.

        Returns
        -------
        model : statsmodels.tsa.arima.ARIMA
            The ARIMA model fit to the training data.

        """
        model = auto_arima(training_data, start_p=1, start_q=1,
                      test='adf',
                      max_p=20, max_q=10,
                      m=1,             
                      max_d=5,          
                      seasonal=False,   
                      start_P=0, 
                      D=None, 
                      trace=True,
                      error_action='ignore',  
                      suppress_warnings=True, 
                      stepwise=True)
        
        with open('./model/Arima_Model.pkl', 'wb') as pkl:
            pickle.dump(model, pkl)
        
        return model
    
    def TestArimaModel(self, test, training_data, p, d, q):
        """
        Tests the ARIMA model on the test data and returns the errors and predictions.

        Parameters
        ----------
        test : array-like
            The time series data used to test the ARIMA model.
        training_data : array-like
            The time series data used to train the ARIMA model.
        p : int
            The order of the autoregressive (AR) component.
        d : int
            The order of the differencing (I) component.
        q : int
            The order of the moving average (MA) component.

        Returns
        -------
        training_data : array-like
            The time series data used for training and testing the ARIMA model.
        error_list : list
            The list of errors between the predicted values and the expected values.
        prediction_list : list
            The list of predicted values.

        """
        add_error_list = []
        multi_error_list = []
        prediction_list = []
        
        for i in test:
            model = sm.tsa.arima.ARIMA(training_data, order=(p, d, q))
            model_fit = model.fit()
            predicted_value = model_fit.forecast()
            predicted_value = predicted_value[0]
            
            # Dữ liệu cho tuần tự tự cộng
            add_error = i-predicted_value
            add_error_list.append(add_error)
            
            # Dữ liệu cho tuần tự tự nhân
            multi_error = i/predicted_value
            multi_error_list.append(multi_error)
            
            prediction_list.append(predicted_value)
            training_data.append(i)
            print('predicted=%f, expected=%f add_error=%f multi_error=%f' % (predicted_value , i ,add_error, multi_error))
            
        return add_error_list, multi_error_list, prediction_list
    
class GAN:
    def __init__(self, generator, discriminator, opt):
        """
        Initialize the GAN class.

        Parameters
        ----------
        generator : tf.keras.models.Model
            The generator model used to generate fake data.
        discriminator : tf.keras.models.Model
            The discriminator model used to determine whether real or fake data is being input.
        opt : dict
            A dictionary containing the optimization hyperparameters.
        """
        self.opt = opt
        self.lr = opt["lr"]
        self.generator = generator
        self.discriminator = discriminator
        self.cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        self.generator_optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)
        self.discriminator_optimizer = tf.keras.optimizers.Adam(learning_rate=self.lr)
        self.batch_size = self.opt['bs']
        self.checkpoint_dir = '../training_checkpoints'
        self.checkpoint_prefix = os.path.join(self.checkpoint_dir, "ckpt")
        self.checkpoint = tf.train.Checkpoint(generator_optimizer=self.generator_optimizer,
                                              discriminator_optimizer=self.discriminator_optimizer,
                                              generator=self.generator,
                                              discriminator=self.discriminator)

    def discriminator_loss(self, real_output, fake_output):
        """
        The loss function used to train the discriminator.

        Parameters
        ----------
        real_output : tf.Tensor
            The output of the discriminator for real data.
        fake_output : tf.Tensor
            The output of the discriminator for fake data.

        Returns
        -------
        total_loss : tf.Tensor
            The total loss calculated by adding the real and fake loss terms.
        """
        real_loss = self.cross_entropy(tf.ones_like(real_output), real_output)
        fake_loss = self.cross_entropy(tf.zeros_like(fake_output), fake_output)
        total_loss = real_loss + fake_loss
        return total_loss

    def generator_loss(self, fake_output):
        """
        The loss function used to train the generator.

        Parameters
        ----------
        fake_output : tf.Tensor
            The output of the discriminator for fake data.

        Returns
        -------
        gen_loss : tf.Tensor
            The generator loss calculated by comparing the fake data output with ones.
        """
        return self.cross_entropy(tf.ones_like(fake_output), fake_output)

    @tf.function
    def train_step(self, real_x, real_y, yc, X_val, y_val):
        """
        The training step used during the GAN training process.

        Parameters
        ----------
        real_x : tf.Tensor
            The input data for real data.
        real_y : tf.Tensor
            The target data for real data.
        yc : tf.Tensor
            The conditioning data for both real and fake data.

        Returns
        -------
        real_y : tf.Tensor
            The output of the discriminator for real data.
        fake_price : tf.Tensor
            The generated data from the generator.
        loss : dict
            A dictionary containing the discriminator and generator losses.
        """
        with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
            generated_data = self.generator(real_x, training=True)
            generated_data_reshape = tf.reshape(generated_data, [generated_data.shape[0], generated_data.shape[1], 1])

            d_fake_input = tf.concat([tf.cast(generated_data_reshape, tf.float64), yc], axis=1)
            real_y_reshape = tf.reshape(real_y, [real_y.shape[0], real_y.shape[1], 1])

            d_real_input = tf.concat([real_y_reshape, yc], axis=1)

            d_fake_input = tf.reshape(d_fake_input, [d_fake_input.shape[0], d_fake_input.shape[1]])
            d_real_input = tf.reshape(d_real_input, [d_real_input.shape[0], d_real_input.shape[1]])

            real_output = self.discriminator(d_real_input, training=True)
            fake_output = self.discriminator(d_fake_input, training=True)

            gen_loss = self.generator_loss(fake_output)
            disc_loss = self.discriminator_loss(real_output, fake_output)

        gradients_of_generator = gen_tape.gradient(gen_loss, self.generator.trainable_variables)
        gradients_of_discriminator = disc_tape.gradient(disc_loss, self.discriminator.trainable_variables)

        self.generator_optimizer.apply_gradients(zip(gradients_of_generator, self.generator.trainable_variables))
        self.discriminator_optimizer.apply_gradients(
            zip(gradients_of_discriminator, self.discriminator.trainable_variables))
        
        # Validate
        generated_val_data = self.generator(X_val, training=False)

        return y_val, generated_val_data, {'d_loss': disc_loss, 'g_loss': gen_loss}

    def train(self, real_x, real_y, yc, opt, X_val, y_val, type_generator, type_discriminator, data_name):
        """
        The main training method used to train the GAN.

        Parameters
        ----------
        real_x : np.ndarray
            The input data for real data.
        real_y : np.ndarray
            The target data for real data.
        yc : np.ndarray
            The conditioning data for both real and fake data.
        opt : dict
            A dictionary containing the optimization hyperparameters.

        Returns
        -------
        best_model : tf.keras.models.Model
            The best model based on the validation loss.
        best_loss : float
            The best validation loss.
        best_epoch : int
            The best epoch based on the validation loss.
        """
        best_model = None
        best_loss = float('inf')
        best_epoch = 0
        epochs = opt["epoch"]

        for epoch in range(epochs):            
            real_price, fake_price, loss = self.train_step(real_x, real_y, yc, X_val, y_val)
            new_loss = self.calculate_rmse(real_price, fake_price)
            print(f'[{epoch}/{epochs}]', loss)
            
            if epoch < 30:
                best_loss = new_loss   
                best_epoch = epoch
                best_model = self.generator
                tf.keras.models.save_model(self.generator, f'./model/GAN_Model_{type_generator}_{type_discriminator}_{data_name}.h5')
                self.checkpoint.save(file_prefix=self.checkpoint_prefix + f'-{epoch}')

            else: 
                if new_loss < best_loss:
                    best_loss = new_loss   
                    best_epoch = epoch
                    best_model = self.generator
                    tf.keras.models.save_model(self.generator, f'./model/GAN_Model_{type_generator}_{type_discriminator}_{data_name}.h5')
                    self.checkpoint.save(file_prefix=self.checkpoint_prefix + f'-{epoch}')
        
        return best_model, best_loss, best_epoch

    def calculate_rmse(self, real_price, fake_price):
        """
        Calculates the root mean squared error (RMSE) between two arrays of numbers.

        Parameters
        ----------
        real_price : np.ndarray
            The array of real prices.
        fake_price : np.ndarray
            The array of generated prices.

        Returns
        -------
        rmse : float
            The RMSE between the real and fake prices.

        Raises
        ------
        AssertionError
            If the lengths of the real_price and fake_price arrays are not the same.

        """
        assert len(real_price) == len(fake_price), "Kích thước của hai tập dữ liệu không khớp"
        real_price = np.array(real_price)
        fake_price = np.array(fake_price)
        squared_diff = (real_price - fake_price) ** 2
        mean_squared_error = np.mean(squared_diff)
        rmse = np.sqrt(mean_squared_error)

        return rmse
    
    def grid_search_gan(X_train, y_train, yc_train, generator, discriminator, X_val, y_val, type_generator, type_discriminator, data_name):
        """
        This function performs a grid search over the hyperparameters of the GAN model, such as the learning rate, batch size, and number of epochs.

        Parameters:
        real_x (numpy.ndarray): The input data for real data.
        real_y (numpy.ndarray): The target data for real data.
        yc (numpy.ndarray): The conditioning data for both real and fake data.
        generator (tf.keras.models.Model): The generator model used to generate fake data.
        discriminator (tf.keras.models.Model): The discriminator model used to determine whether real or fake data is being input.
        type_generator (str): The type of generator model to use (e.g., "lstm", "gru", etc.).
        type_discriminator (str): The type of discriminator model to use (e.g., "mlp", "cnn", etc.).
        lr_grid (list): A list of learning rates to try.
        bs_grid (list): A list of batch sizes to try.
        epochs_grid (list): A list of numbers of epochs to try.

        Returns:
        best_model (tf.keras.models.Model): The best model based on the validation loss.
        best_epoch (int): The best epoch based on the validation loss.
        best_lr (float): The best learning rate based on the validation loss.
        best_bs (int): The best batch size based on the validation loss.

        """
        # lr_grid = [0.0005, 0.001, 0.0015, 0.002]
        # bs_grid = [32, 64, 128]
        # epochs_grid = [10, 50, 100]
        
        lr_grid = [0.0005]
        bs_grid = [32]
        epochs_grid = [10]

        best_loss = float('inf')
        best_epoch = None
        best_model = None
        best_lr = None
        best_bs = None

        for lr in lr_grid:
            for bs in bs_grid:
                for epochs in epochs_grid:
                    opt = {"lr": lr, "epoch": epochs, 'bs': bs}
                    print("epoch: ", epochs," lr: ", lr," bs: ", bs)
                    gan = GAN(generator, discriminator, opt)
                    model, loss, epoch = gan.train(X_train, y_train, yc_train, opt, X_val, y_val, type_generator, type_discriminator, data_name)

                    print(loss, best_loss)
                    if loss < best_loss:
                        best_loss = loss
                        best_lr = lr
                        best_bs = bs
                        best_epoch = epoch
                        best_model = model

        return best_model, best_epoch, best_lr, best_bs
    
    @tf.function 
    def eval_op(self, generator, X_test): 
        """
        This function is used to evaluate the performance of the generator model.

        Parameters:
        generator (tf.keras.models.Model): The generator model used to generate fake data.
        X_test (numpy.ndarray): The input data for testing the generator model.

        Returns:
        generated_data (numpy.ndarray): The generated data from the generator model.
        """
        generated_data = generator(X_test, training = False)
        return generated_data