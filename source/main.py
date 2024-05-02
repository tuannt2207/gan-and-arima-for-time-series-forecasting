import time
import pandas as pd
import streamlit as st
import tensorflow as tf
from data import DataProcessor
from model import ArimaModel, Model, GAN
from hybrid import Hybrid
from visualization import plot_train_test_data, plot_prediction
from utils import ClearCache, LoadData, Score
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="GAN",
    page_icon="",
)

st.write("# Dự Báo Dữ Liệu Chuỗi Thời Gian Sử Dụng Mô Hình Lai Ghép GAN Và ARIMA")
st.divider()
st.sidebar.write("# Thiết lập mô hình")

# Global variables
df = None
df_target = None
df_scaled = None
model = None
d = None
t = None
train_size = None
degree = None
unit = None
epoch= None
batch_size = None
w = None
scaler = None
test_size = None
train = None
test = None
train_time = None
test_time = None
predict = None
actual = None
info_table = None
result_table = None
metric_table = None
metrics = None
learning_rate = None
generator = None
discriminator = None

# Sidebar
# Select model from the list

model = st.sidebar.selectbox(
    "**Chọn mô hình để dự đoán:**",
    ["RNN", "LSTM", "BiLSTM", "GRU", "FFNN", "GAN", "Hybrid"],
    on_change=ClearCache).lstrip('*').rstrip('*')

if model == "GAN":
    col01, col02 = st.sidebar.columns(2)
    with col01:
        generator = st.selectbox(
        "**Chọn Generator:**",
        ["RNN", "GRU", "FFNN"],
        on_change=ClearCache).lstrip('*').rstrip('*')
    with col02:
        discriminator = st.selectbox(
        "**Chọn Discriminator:**",
        ["RNN", "GRU", "FFNN"],
        on_change=ClearCache).lstrip('*').rstrip('*')

if model == "Hybrid":
    hybrid_method = st.sidebar.selectbox(
    "**Chọn phương pháp lai ghép:**",
    ["Tuần tự cộng", "Tuần tự nhân", "Song song"],
    on_change=ClearCache).lstrip('*').rstrip('*')

    list_hybrid_method ={
       "Tuần tự cộng": "AddModel",
        "Tuần tự nhân": "MultiplyModel",
       "Song song": "ParallelModel",
    }

    hybrid_method = list_hybrid_method[hybrid_method]
            

# Select input length
col11, col21 = st.sidebar.columns(2)
with col11:
    input_dim = st.number_input('**Số ngày dùng để dự đoán:**',
                            value=10, step=1, min_value=1, on_change=ClearCache)

with col21:
    output_dim = st.number_input('**Số ngày muốn dự đoán:**', value=1,
                            step=1, min_value=1, on_change=ClearCache)

# Select train/test rate
train_size = st.sidebar.slider('**Tỉ lệ training**', 1, 99, 80)
split_ratio = train_size/100

# Select epoch and batch size
col13, col23 = st.sidebar.columns(2)
with col13:
    epochs = st.number_input(
        '**SL Epoch**', value=165, step=1, min_value=1, on_change=ClearCache)
with col23:
    batch_size = st.number_input(
        '**SL Batch Size**', value=128, step=1, min_value=1, on_change=ClearCache)

# Select learning rate and activation function
col14, col24 = st.sidebar.columns(2)
with col14:
    learning_rate = st.number_input(
        "**Chọn Learning Rate**", value=0.0001, step=0.00005, min_value=0.0, format="%.5f")

with col24:
    activation = st.selectbox(
        '**Chọn Activation funcion**', ('relu', 'sigmoid', 'tanh', 'leaky_relu' ), on_change=ClearCache)

# Body
# Upload file
st.header("Dữ liệu")
uploaded_file = st.file_uploader(
    "Chọn tệp dữ liệu", type=["csv"], on_change=ClearCache)

if uploaded_file is not None:
    file_name = uploaded_file.name

    list_data_name ={
        "1_weather.csv": "weather",
        "3_Gold_Price.csv": "weather",
        "8_DauTho Historical Data.csv": "DauTho",
        "9_monthly-beer-production-in-austr.csv": "monthly_beer_production",
    }

    data_name = list_data_name[file_name]
    print("data_name", data_name)

    df = LoadData(uploaded_file)
    dataProcessor = DataProcessor()
    arimaModel = ArimaModel()
    _model = Model()
    data = dataProcessor.preprocess_data(df)
    _hybrid = Hybrid()


    # Data Information
    st.subheader('Thông tin tập dữ liệu ')
    st.dataframe(data, width=800)

    # Data Visualization
    st.subheader('Biểu đồ đường tập dữ liệu ')
    column_names = data.columns.tolist()
    selected_predict_column_name = st.selectbox(
        "**Choose a column**", column_names)
    st.line_chart(data=data, y=selected_predict_column_name)

    # Filter Data
    data = data[selected_predict_column_name]
    
    # Data Normalization
    scale_data, scaler = dataProcessor.normalize_data(data)
    
    # Train/Test Data
    train, test = dataProcessor.split_train_test(scale_data, split_ratio)
    plot_train_test_data(train, test)

    # Validate Data
    validate_len = int(len(train)*0.8)
    train, validate = train[:validate_len] , train[validate_len:]
    
    # Optimize
    if model == "Hybrid":
        st.divider()
        st.header("Quá trình Optimize")
        if st.button('Optimize', type="primary"):
            with st.spinner('Mô hình đang được optimize, xin vui lòng đợi.'):
                start_time = time.time()
                
                if hybrid_method == 'AddModel':
                    prediction_hybrid = _hybrid.addModel(input_dim, output_dim, train, test, validate, 7, isOptimal=True)
                elif hybrid_method == 'MultiplyModel':
                    prediction_hybrid = _hybrid.multiModel(input_dim, output_dim, train, test, validate, 7, isOptimal=True)
                elif hybrid_method == 'ParallelModel':
                    prediction_hybrid = _hybrid.parallelModel(input_dim, output_dim, train, test, validate, 7, isOptimal=True)
                
                # # Visualization of predict and actual values
                # st.subheader("Đồ thị dự đoán và thực tế")
                # plot_prediction(prediction_hybrid, test[7:])
                                         
                # # Evaluate forecast
                # mae, rmse, mape, cv_rmse = _model.evaluate_forecast(test[7:], prediction_hybrid)                
                # data = {
                #     'Metric': ['MAE', 'RMSE', 'MAPE', 'CV_RMSE'],
                #     'Value': [mae, rmse, mape, cv_rmse] 
                # }
                # df = pd.DataFrame(data)
                # st.subheader("Thông số đánh giá")
                # st.dataframe(df)
                st.success('Optimize thành công!', icon="✅")
                
                train_time = "{:.2f}".format(time.time() - start_time)

    # Training
    st.divider()
    st.header("Quá trình huấn luyện mô hình")
    if st.button('Huấn luyện Mô Hình với tham số tự chọn', type="primary"):
        with st.spinner('Mô hình đang được huấn luyện, xin vui lòng đợi.'):
            start_time = time.time()

            if model == 'RNN':
                train = _model.RNN_Model(input_dim , output_dim , feature_size = 1, epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate)
            elif model == 'LSTM':
                train = _model.LSTM_Model(input_dim , output_dim, feature_size = 1,epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate)
            elif model == 'BiLSTM':
                train = _model.BiLSTM_Model(input_dim , output_dim, feature_size = 1, epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate)
            elif model == 'GRU':
                train = _model.GRU_Model(input_dim , output_dim, feature_size = 1, epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate)
            elif model == 'FFNN':
                train = _model.FFNN_Model(input_dim , output_dim, feature_size = 1,epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate)
            elif model == 'GAN':
                train = _model.GAN_Model(input_dim , output_dim, feature_size = 1,epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate, type_generator = generator, type_discriminator = discriminator, optimize = False)
            elif model == 'Hybrid':
                if hybrid_method == 'AddModel':
                    p, d, q, ganModel = _hybrid.TrainAddModel(input_dim, output_dim, epochs, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, 7)

                elif hybrid_method == 'MultiplyModel':
                    p, d, q, ganModel = _hybrid.TrainMultiModel(input_dim, output_dim, epochs, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, 7)

                elif hybrid_method == 'ParallelModel':
                    p, d, q, ganModel = _hybrid.TrainParallelModel(input_dim, output_dim, epochs, batch_size, learning_rate, train, test, validate, hybrid_method, data_name, 7)
            
            st.success('Huấn luyện mô hình thành công!', icon="✅")
            train_time = "{:.2f}".format(time.time() - start_time)
    # Testing
    st.divider()
    st.header("Quá trình kiểm thử mô hình")
    if st.button('Kiểm thử mô hình', type="primary"):
        with st.spinner('Mô hình đang được kiểm thử, xin vui lòng đợi.'):
            try:
                start_time = time.time()
                try:
                    if model == "GAN":
                        ganModel = tf.keras.models.load_model(f'./model/GAN_Model.h5')
                        predict, actual = _model.testing_model(ganModel, test, 7)
                    elif model == "Hybrid":
                        p, d, q = _hybrid.TrainArima(train)
                        ganModel = tf.keras.models.load_model(f'./model/GAN_With_Arima_{hybrid_method}_{data_name}.h5')
                        predict, actual = _hybrid.TestHybridModel(test, train, 7, p, d, q, ganModel, hybrid_method)

                except AttributeError:
                    st.write('Không có mô hình')
                
                test_time = "{:.2f}".format(time.time() - start_time)

                st.session_state.test_time = test_time
                st.session_state.predict = predict
                st.session_state.actual = actual
                st.success('Thử nghiệm mô hình thành công!', icon="✅")

                # # # Result
                # predict = scaler.inverse_transform(predict.reshape(-1,1))
                # actual = scaler.inverse_transform(actual.reshape(-1,1))

                # dfpredict = pd.DataFrame({'Dự đoán': predict.flatten()})
                # dfactual = pd.DataFrame({'Thực tế': actual.flatten()})

                # result_table = pd.concat([dfpredict, dfactual], axis=1)

                # st.session_state.result_table = result_table
                # st.subheader("Thông tin kết quả")
                # st.dataframe(result_table.style.background_gradient(axis=0), width=800)

                # Visualization of predict and actual values
                st.subheader("Đồ thị dự đoán và thực tế")
                plot_prediction(predict, actual)
                                            
                # Evaluate forecast
                mae, rmse, mape, cv_rmse = _model.evaluate_forecast(test[7:], predict)                
                data = {
                    'Metric': ['MAE', 'RMSE', 'MAPE', 'CV_RMSE'],
                    'Value': [mae, rmse, mape, cv_rmse] 
                }
                df = pd.DataFrame(data)
                st.subheader("Thông số đánh giá")
                st.dataframe(df)
            except AttributeError:
                st.write('**Vui lòng train tập dữ liệu trước khi test**')

    # #In 5 dòng đầu của dự đoán và thực tế, vẽ biểu đồ
    # try:
    #     st.subheader("")
    #     predict = st.session_state.predict
    #     actual = st.session_state.actual

    #     predict = scaler.inverse_transform(predict.reshape(-1,1))
    #     actual = scaler.inverse_transform(actual.reshape(-1,1))

    #     # st.subheader("Biểu đồ giá thực tế và dự đoán")
    #     # plot_prediction(predict, actual)

    #     # Tính lỗi
    #     st.subheader('Các thông số đánh giá')
    #     metrics = Score(predict, actual)
    #     metrics.update({"Thời gian test": st.session_state.test_time})
    #     print(metrics)
    #     metric_table = pd.DataFrame(metrics, index=[model])
    #     st.session_state.metric_table = metric_table
    
    #     st.table(metric_table)

    # except AttributeError:
    #     predict = None
    #     actual = None

                
