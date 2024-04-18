import streamlit as st
import numpy as np
import statsmodels.api as sm
import pmdarima as pm
from model import Model, ArimaModel, GAN
from data import DataProcessor
import tensorflow as tf
from visualization import display_best_info

class Hybrid:
    def __init__(self):
        self._arimaModel = ArimaModel()
        self._model = Model()
        # _gan = GAN()
        self._dataProcessor = DataProcessor()


    def Arima(self, train, test):

        # Train Arima Model
        model = self._arimaModel.ArimaModel(train)
        p, d, q = model.order
        st.write('Thông số p, d, q tốt nhất: ',p, d, q)
        st.write(model.summary())
        
        # Test Arima Model
        add_error_list, multi_error_list, prediction_list = self._arimaModel.TestArimaModel(test, train, p, d, q)
        mae, rmse, mape, cv_rmse = self._model.evaluate_forecast(test, prediction_list)
        print("mae:", mae)
        print("rmse:", rmse)
        print("mape:", mape)
        print("cv_rmse:", cv_rmse)

        return prediction_list, add_error_list, multi_error_list, p, d, q
    
    def Gan(self, input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, sequence_length = 7, isOptimal= False):
        # Chuẩn bị dữ liệu
        X_train, y_train = self._dataProcessor.create_sequences(train, sequence_length)
        X_test, y_test = self._dataProcessor.create_sequences(test, sequence_length)
        yc_train = X_train
        yc_test = X_test

        X_val, y_val = self._dataProcessor.create_sequences(validate, sequence_length)
        
        if (isOptimal):
            input_dim = X_train.shape[1]
            output_dim = y_train.shape[1]
            generator = self._model.make_generator_model(input_dim, output_dim)
            discriminator = self._model.make_discriminator_model(input_dim)
            best_model, best_epoch, best_lr, best_bs = GAN.grid_search_gan(X_train, y_train, yc_train, generator, discriminator, X_val, y_val)
            display_best_info(best_epoch, best_lr, best_bs)
            test_generator = best_model
        else:
            input_dim = X_train.shape[1]
            output_dim = y_train.shape[1]
            generator = self._model.make_generator_model(input_dim, output_dim)
            discriminator = self._model.make_discriminator_model(input_dim)
            opt = {"lr": learning_rate, "epoch": epoch, 'bs': batch_size}
            gan = GAN(generator, discriminator, opt)
            best_model, best_loss, best_epoch = gan.train(X_train, y_train, yc_train, opt, X_val, y_val)
            test_generator = best_model
            
        @tf.function 
        def eval_op(generator, real_x):
            generated_data = generator(real_x, training = False)
            return generated_data

        # Testing trên GAN
        predictions_gan = eval_op(test_generator, X_test)
    
        return predictions_gan

    def addModel(self, input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, sequence_length = 7, isOptimal= False):
        print('>>>epoch, batch_size, learning_rate', epoch, batch_size, learning_rate)
        
        # Dự báo bằng Arima Model
        arimaPredict, add_error_list, multi_error_list, p, d, q = self.Arima(train, test)
    
        # Chuẩn bị dữ liệu
        add_error_list = np.array(add_error_list)
        model = sm.tsa.arima.ARIMA(train, order=(2,1,1))
        model_fit_train = model.fit()
        training_error = model_fit_train.resid
        training_error = training_error.reshape(-1, 1)
        
        # Dự báo bằng GAN Model
        ganPredict = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, training_error, add_error_list, validate, sequence_length, isOptimal)

        # Ghép lai
        ganPredict =(ganPredict.numpy().reshape(-1).tolist())
        prediction_final_list = [x + y for x, y in zip(arimaPredict[sequence_length:], ganPredict)]

        return prediction_final_list

    def multiModel(self,input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, sequence_length =7 , isOptimal= False):
        # Dự báo bằng Arima Model
        arimaPredict, add_error_list, multi_error_list, p, d, q = self.Arima(train, test)
    
        # Chuẩn bị dữ liệu
        multi_error_list = np.array(multi_error_list)        
        model2 = pm.ARIMA(order=(p, d, q))
        fitted_values = model2.fit(train).predict_in_sample().tolist()
        training_error = [a / b for a, b in zip(train, fitted_values)]
        training_error = np.array(training_error).reshape(-1, 1)
        
        # Dự báo bằng GAN Model
        ganPredict = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, training_error, multi_error_list, validate, sequence_length, isOptimal)

        # Ghép lai
        ganPredict =(ganPredict.numpy().reshape(-1).tolist())
        prediction_final_list = [x * y for x, y in zip(arimaPredict[sequence_length:], ganPredict)]
        

        return prediction_final_list

    def parallelModel(self,input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, sequence_length = 7 , isOptimal= False):        
        # Dự báo bằng Arima Model
        arimaPredict, add_error_list, multi_error_list, p, d, q = self.Arima(train, test)

        train = np.array(train)
        train = train.reshape(-1,1)

        # Dự báo bằng GAN Model
        ganPredict = self.Gan(input_dim, output_dim, epoch, batch_size, learning_rate, train, test, validate, sequence_length, isOptimal)

        # Biến đổi dữ liệu trả về từ GAN
        predictions_gan_list =(ganPredict.numpy().reshape(-1).tolist())

        # Tính Omega
        omega = self.omegaCalculation(arimaPredict[:7], predictions_gan_list, test[:7])
        print("omega: ", omega)

        # Lai ghép
        prediction_final_list = [x*omega + y*(1-omega) for x, y in zip(arimaPredict[sequence_length:], predictions_gan_list)]
        return prediction_final_list

    def omegaCalculation(self, arimaPredict, ganPredict, test):
        numerator = 0
        denominator = 0
        for i in range(len(arimaPredict)):
            numerator += (arimaPredict[i] - ganPredict[i]) * (test[i] - ganPredict[i])
            denominator += (arimaPredict[i]-ganPredict[i]) ** 2

        return numerator/denominator
    