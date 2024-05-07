import streamlit as st
import numpy as np
import statsmodels.api as sm
import pmdarima as pm
from model import Model, ArimaModel, GAN
from data import DataProcessor
import tensorflow as tf
import pandas as pd
from visualization import display_best_info

class Hybrid:
    def __init__(self):
        self._arimaModel = ArimaModel()
        self._model = Model()
        self._dataProcessor = DataProcessor()
    
    def Gan(self, input_dim, output_dim, epoch, batch_size, learning_rate, train, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length = 7, isOptimal= False):
        # Chuẩn bị dữ liệu
        X_train, y_train = self._dataProcessor.create_sequences(train, sequence_length)
        yc_train = X_train
        X_val, y_val = self._dataProcessor.create_sequences(validate, sequence_length)
        
        input_dim = X_train.shape[1]
        output_dim = y_train.shape[1]
        generator = self._model.make_generator_model(input_dim, output_dim, type_generator)
        discriminator = self._model.make_discriminator_model(input_dim, type_discriminator)
        
        if (isOptimal):
            best_model, best_epoch, best_lr, best_bs = GAN.grid_search_gan(X_train, y_train, yc_train, generator, discriminator, X_val, y_val, type_generator, type_discriminator)
            display_best_info(best_epoch, best_lr, best_bs)

        else:
            opt = {"lr": learning_rate, "epoch": epoch, 'bs': batch_size}
            gan = GAN(generator, discriminator, opt)
            best_model, best_loss, best_epoch = gan.train(X_train, y_train, yc_train, opt, X_val, y_val, type_generator, type_discriminator)

        tf.keras.models.save_model(best_model, f'./model/GAN_With_Arima_{hybrid_method}_{data_name}.h5')
        return best_model, best_epoch

    def omegaCalculation(self, arimaPredict, ganPredict, test):
        numerator = 0
        denominator = 0
        for i in range(len(arimaPredict)):
            numerator += (arimaPredict[i] - ganPredict[i]) * (test[i] - ganPredict[i])
            denominator += (arimaPredict[i]-ganPredict[i]) ** 2

        return numerator/denominator
    
    def TrainArima(self, train):

        # Train Arima Model
        model = self._arimaModel.ArimaModel(train)
        p, d, q = model.order
        st.write('Thông số p, d, q tốt nhất: ',p, d, q)
        st.write(model.summary())

        return p, d, q
    
    def TrainAddModel(self, input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length = 7, isOptimal= False):
        # Train Arima
        p, d, q = self.TrainArima(train)
    
        # Chuẩn bị dữ liệu Train Gan
        model = sm.tsa.arima.ARIMA(train, order=(p, d, q))
        model_fit_train = model.fit()
        training_error = model_fit_train.resid
        training_error, scaler = self._dataProcessor.standard_data(training_error)

        # Split train/validate
        validate_len = int(len(training_error)*0.8)
        train, validate = training_error[:validate_len] , training_error[validate_len:]
        train = np.array(train).reshape(-1, 1)

        # Train Gan
        ganModel = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, train, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length, isOptimal)

        return p, d, q, ganModel

    def TrainParallelModel(self,input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length = 7 , isOptimal= False):
        # Dự báo bằng Arima Model
        p, d, q = self.TrainArima(train)

        train = np.array(train)
        train = train.reshape(-1,1)

        # Dự báo bằng GAN Model
        ganModel = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, train, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length, isOptimal)

        return p, d, q, ganModel
    
    def TrainMultiModel(self,input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length =7 , isOptimal= False):
        # Dự báo bằng Arima Model
        p, d, q = self.TrainArima(train)
    
        # Chuẩn bị dữ liệu   
        model = pm.ARIMA(order=(p, d, q))
        fitted_values = model.fit(train).predict_in_sample().tolist()
        training_error = [a / b for a, b in zip(train, fitted_values)]
        training_error, scaler = self._dataProcessor.standard_data(training_error)
        
        # Split train/validate
        validate_len = int(len(training_error)*0.8)
        train, validate = training_error[:validate_len] , training_error[validate_len:]
        train = np.array(train).reshape(-1, 1)

        # Train Gan
        ganModel = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, train, validate, hybrid_method, data_name, type_generator, type_discriminator, sequence_length, isOptimal)

        return p, d, q, ganModel
        
    def TestHybridModel(self, test, train, sequence_length, p, d, q, ganModel, method):
        predictFinal = []
        y_test = []
        add_error_list, multi_error_list, predictArima = self._arimaModel.TestArimaModel(test, train, p, d, q)
        
        @tf.function 
        def eval_op(generator, real_x):
            generated_data = generator(real_x, training = False)
            return generated_data
        
        if method == 'AddModel':
            add_error_list, scaler = self._dataProcessor.standard_data(add_error_list)
            X_test, y_test = self._dataProcessor.create_sequences(add_error_list, sequence_length)
            predictGan = eval_op(ganModel, X_test)
            predictGan =(predictGan.numpy().reshape(-1).tolist())
            predictGan = self._dataProcessor.denormalize_data(predictGan, scaler)
            y_test = self._dataProcessor.denormalize_data(y_test, scaler)
            
            predictFinal = [x + y for x, y in zip(predictArima[sequence_length:], predictGan)]

        if method == 'MultiplyModel':
            multi_error_list, scaler = self._dataProcessor.standard_data(multi_error_list)
            X_test, y_test = self._dataProcessor.create_sequences(multi_error_list, sequence_length)
            predictGan = eval_op(ganModel, X_test)
            predictGan =(predictGan.numpy().reshape(-1).tolist())
            predictGan = self._dataProcessor.denormalize_data(predictGan, scaler)
            y_test = self._dataProcessor.denormalize_data(y_test, scaler)
            
            predictFinal = [x * y for x, y in zip(predictArima[sequence_length:], predictGan)]
            
        if method == 'ParallelModel':
            X_test, y_test = self._dataProcessor.create_sequences(test, sequence_length)
            predictGan = eval_op(ganModel, X_test)
            predictGan =(predictGan.numpy().reshape(-1).tolist())
            omega = self.omegaCalculation(predictArima[:sequence_length], predictGan, test[:sequence_length])
            print(omega)

            predictFinal = [x*omega + y*(1-omega) for x, y in zip(predictArima[sequence_length:], predictGan)]

        df = pd.DataFrame({"Dự đoán": predictGan, "Thực Tế": y_test})    
        st.line_chart(df, use_container_width=True)
        return predictFinal
        