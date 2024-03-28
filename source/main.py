# --------------------------Thư viện------------------------
import time
import os
import sys
import io
import contextlib
import xlwings as xlw
from pickle import load
import re
import win32com.client
import openpyxl as ox
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objs as go
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout, SimpleRNN, GRU, LSTM
from keras.callbacks import Callback
from streamlit.logger import get_logger
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import RandomizedSearchCV
from data import DataProcessor
from model import ArimaModel, Model, GAN
from hybrid import Hybrid
import statsmodels.api as sm

st.set_page_config(
    page_title="GAN",
    page_icon="",
)

st.write("# Dự Báo Dữ Liệu Chuỗi Thời Gian Sử Dụng Mô Hình Lai Ghép GAN Và ARIMA")
st.divider()
st.sidebar.write("# Thiết lập mô hình")

# ------------------------- Biến toàn cục ------------------------- #
output_path = "./report/report.xlsx"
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

# ------------------------- Hàm ------------------------- #
# 1. Hàm load dữ liệu
@st.cache_data
def LoadData(uploaded_file):
    df = pd.read_csv(uploaded_file)
    return df

# 2. Hàm xuất kết quả ra file CSV
@st.cache_data
def SaveResult(result_table, metric_table, info_table, sheet_name):
    if os.path.exists(output_path) is False:
        ox.Workbook().save(output_path)

@st.cache_data
def Mape(actual, predict):
    n = len(actual)
    mape_sum = 0.0
    
    for i in range(n):
        if actual[i] != 0:  # Tránh chia cho 0
            mape_sum += abs((actual[i] - predict[i]) / actual[i])

    mape = (mape_sum / n) * 100
    return mape[0]

# 3. Hàm đánh giá độ chính xác
@st.cache_data
def Score(predict, actual):
    mae = mean_absolute_error(actual, predict)
    rmse = np.sqrt(mean_squared_error(actual, predict))
    mape = Mape(actual, predict)
    cv_rmse = rmse / np.mean(actual)

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "CV(RMSE)": cv_rmse
    }
    print(metrics)
    return metrics

# 4. Hàm xuất kết quả
@st.cache_data
def SaveResult(result_table, metric_table, info_table, sheet_name):
    if os.path.exists(output_path) is False:
        ox.Workbook().save(output_path)

    try:
        temp_output_path = "temp_output.xlsx"
        with pd.ExcelWriter(temp_output_path, engine='xlsxwriter') as writer:
            worksheet = writer.book.add_worksheet(sheet_name)
            metric_table.to_excel(writer, sheet_name=sheet_name)
            info_table.to_excel(writer, sheet_name=sheet_name,
                                index=False, startrow=4)
            result_table.to_excel(writer, sheet_name=sheet_name, startcol=8)
            workbook = writer.book

            header_format = workbook.add_format(
                {'bold': True, 'bg_color': 'green', 'color': 'white', 'border': 1, 'align': 'center', 'valign': 'vcenter'})
            worksheet.conditional_format(
                'A1:K1', {'type': 'cell', 'criteria': '!=', 'value': '""', 'format': header_format})

            border_format = workbook.add_format(
                {'border': 1, 'align': 'center', 'valign': 'vcenter'})
            worksheet.conditional_format(
                'A2:Z1000', {'type': 'no_blanks', 'format': border_format})

            empty_format = workbook.add_format(
                {'text_wrap': True, 'align': 'center', 'valign': 'vcenter'})
            worksheet.write_blank('A1', None, empty_format)

            worksheet.merge_range('A4:C4', 'Thông tin mô hình', header_format)

            center_format = workbook.add_format(
                {'align': 'center', 'valign': 'vcenter'})

            worksheet.set_column('B:B', None, center_format, {
                                 'first_row': 5, 'last_row': 16})

            worksheet.autofit()

        with xlw.Book(temp_output_path) as source_wb, xlw.Book(output_path) as target_wb:
            source_sheet = source_wb.sheets[sheet_name]
            try:
                target_sheet = target_wb.sheets.add(sheet_name)
            except ValueError:
                target_sheet = target_wb.sheets[sheet_name]

            source_sheet.api.Copy(Before=target_sheet.api)

            target_wb.sheets[1].delete()

            target_wb.sheets[0].name = sheet_name
            target_wb.save()

        os.remove(temp_output_path)

        try:
            xl = win32com.client.gencache.EnsureDispatch("Excel.Application")
            xl.Quit()
        except Exception as e:
            print(f"An error occurred: {e}")

        st.write(
            f'**Kết quả đã được lưu trong report/output sheet {sheet_name}**')
    except (PermissionError, NameError) as error:
        st.write('**Không thể lưu, vui lòng đóng ứng dụng Excel đang mở**')

#5. Hàm xuất nội dung trong terminal ra streamlit
@contextlib.contextmanager
def stdout_redirect():
    new_target = io.StringIO()
    old_target, sys.stdout = sys.stdout, new_target
    try:
        yield new_target
    finally:
        sys.stdout = old_target



#6. Hàm xóa dữ liệu lưu trong streamlit
def ClearCache():
    st.session_state.clear()

# --------------------Sidebar--------------------
# Chọn mô hình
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
            

# Chọn ngày để dự đoán
col11, col21 = st.sidebar.columns(2)
with col11:
    input_dim = st.number_input('**Số ngày dùng để dự đoán:**',
                            value=10, step=1, min_value=1, on_change=ClearCache)

with col21:
    output_dim = st.number_input('**Số ngày muốn dự đoán:**', value=1,
                            step=1, min_value=1, on_change=ClearCache)

# Chọn tỉ lệ chia tập train/test
train_size = st.sidebar.slider('**Tỉ lệ training**', 1, 99, 80)
split_ratio = train_size/100

# Chọn SL Epoch & SL Batch Size
col13, col23 = st.sidebar.columns(2)
with col13:
    epochs = st.number_input(
        '**SL Epoch**', value=165, step=1, min_value=1, on_change=ClearCache)
with col23:
    batch_size = st.number_input(
        '**SL Batch Size**', value=128, step=1, min_value=1, on_change=ClearCache)

# Chọn tốc độ học & Chọn cột dự đoán & activation function
col14, col24 = st.sidebar.columns(2)
with col14:
    learning_rate = st.number_input(
        "**Chọn Learning Rate**", value=0.0001, step=0.00005, min_value=0.0, format="%.5f")

with col24:
    activation = st.selectbox(
        '**Chọn Activation funcion**', ('relu', 'sigmoid', 'tanh', 'leaky_relu' ), on_change=ClearCache)

# --------------------Body--------------------
# Chọn tập dữ liệu
st.header("1. Dữ liệu")
uploaded_file = st.file_uploader(
    "Chọn tệp dữ liệu", type=["csv"], on_change=ClearCache)

if uploaded_file is not None:
    file_name = uploaded_file.name
    df = LoadData(uploaded_file)
    dataProcessor = DataProcessor()
    arimaModel = ArimaModel()
    _model = Model()
    data = dataProcessor.preprocess_data(df)

    # Thông tin tập dữ liệu
    st.subheader('Thông tin tập dữ liệu ')
    st.dataframe(data, width=800)

    # Vẽ biểu đồ đường cho tập dữ liệu
    st.subheader('Biểu đồ đường tập dữ liệu ')
    column_names = data.columns.tolist()
    selected_predict_column_name = st.selectbox(
        "**Choose a column**", column_names)
    st.line_chart(data=data, y=selected_predict_column_name)

    # Filter Data
    data = data[selected_predict_column_name]
    
    # Train/Test Data
    train, test = dataProcessor.split_train_test(data, split_ratio)
    
    types = ['Train', 'Test']
    values = [len(train), len(test)]
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=values,
        y=types,
        orientation='h',
        text=values,
        textposition='auto',
        marker=dict(
            color=['rgba(50, 171, 96, 0.6)', 'rgba(96, 50, 171, 0.6)'],
            line=dict(color='rgba(0, 0, 0, 0.5)', width=1),
        )
    ))
    fig.update_layout(
        title='Data Train - Test',
        xaxis_title='Count',
        yaxis_title='Data',
        bargap=0.15,
        bargroupgap=0.1,
    )
    st.plotly_chart(fig)

    # Optimize
    # if model == "GAN":
    #     st.divider()
    #     st.header("Quá trình Optimize")
    #     if st.button('Optimize', type="primary"):
    #         with st.spinner('Mô hình đang được optimize, xin vui lòng đợi.'):
    #             optimize = eda.GAN_Model(input_dim , output_dim, feature_size = 1,epochs=epochs , batch_size=batch_size, activation=activation, learning_rate=learning_rate, type_generator = generator, type_discriminator = discriminator, optimize = True)

    #             best_model, best_epoch, best_lr, best_bs = optimize
            
    #             st.session_state.best_epoch = best_epoch
    #             st.session_state.best_lr = best_lr
    #             st.session_state.best_bs = best_bs
        
    #     try:
    #         st.write('epochs: ', st.session_state.best_epoch)
    #         st.write('batch_size: ', st.session_state.best_bs)
    #         st.write('learning rate: ',  st.session_state.best_lr)
    #     except:
    #         print('Mô hình chưa được optimize')

    #     if st.button('Huấn luyện Mô Hình với tham số optimize', type="primary"):
    #         try:
    #             best_epoch = st.session_state.best_epoch
    #             best_lr = st.session_state.best_lr
    #             best_bs = st.session_state.best_bs
    #             with st.spinner('Mô hình đang được huấn luyện, xin vui lòng đợi.'):
    #                 start_time = time.time()
    #                 train_opt = eda.GAN_Model(input_dim , output_dim, feature_size = 1,epochs=best_epoch , batch_size=best_bs, activation=activation, learning_rate=best_lr, type_generator = generator, type_discriminator = discriminator, optimize = False)
                    
    #                 train_time = "{:.2f}".format(time.time() - start_time)  
    #                 st.success('Huấn luyên mô hình thành công!', icon="✅")

    #                 st.session_state.train_time = train_time
    #         except AttributeError:
    #             st.write('**Vui lòng optimize trước**')

    # Training
    st.divider()
    st.header("2. Quá trình huấn luyện mô hình")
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
                hybrid = Hybrid()
                if hybrid_method == 'Tuần tự cộng':
                    prediction_hybrid = hybrid.addModel()
                elif hybrid_method == 'Tuần tự nhân':
                    prediction_hybrid = hybrid.multiModel()
                elif hybrid_method == 'Song song':
                    prediction_hybrid = hybrid.parallelModel(train,test, 7)

                # print('train type', type(train))
                # training_data = train[:]
                # print('train_data type', type(training_data))

                # # Train Arima Model
                # model = arimaModel.ArimaModel(training_data)
                # p, d, q = model.order
                # st.write('Thông số p, d, q tốt nhất: ',p, d, q)
                # st.write(model.summary())
                
                # # Test Arima Model
                # training_data, error_list, prediction_list = arimaModel.TestArimaModel(test, training_data, p, d, q)
            
                # error_list = np.array(error_list)
                # model = sm.tsa.arima.ARIMA(train, order=(2,1,1))
                # model_fit_train = model.fit()
                # training_error = model_fit_train.resid
                # training_error = training_error.reshape(-1, 1)    
                
                # # Chuẩn bị dữ liệu
                # sequence_length = 7
                # X_train, y_train = dataProcessor.create_sequences(training_data, sequence_length)
                # error_list = error_list.reshape(-1, 1)
                # X_test, y_test = dataProcessor.create_sequences(test, sequence_length)
                # yc_train = X_train
                # yc_test = X_test
                            
                # # Training GAN
                # # input_dim = X_train.shape[1]
                # # output_dim = y_train.shape[1]
                # # opt = {"lr": 0.0001, "epoch": 50, 'bs': 32}
                # # generator = _model.make_generator_model(input_dim, output_dim)
                # # discriminator = _model.make_discriminator_model(input_dim)
                # # gan = GAN(generator, discriminator, opt)
                # # Predicted_price, Real_price, RMSPE = gan.train(X_train, y_train, yc_train, opt)
                
                # test_generator = tf.keras.models.load_model(f'./model/GAN_Model.h5')
                # @tf.function 
                # def eval_op(generator, real_x):
                #     generated_data = generator(real_x, training = False)
                #     return generated_data

                # # Testing trên GAN
                # predictions_gan = eval_op(test_generator, X_test)
                # # print('predicton gan', predictions_gan)
                # print('type gan', type(predictions_gan))
                # print('shape gan', predictions_gan.shape)
                
                # print('predicton arima', len(prediction_list))
                # print('type arima', type(prediction_list))
                
                # # Ghép lai
                # predictions_gan_list =(predictions_gan.numpy().reshape(-1).tolist())
                # print('predictions_gan_list', len(predictions_gan_list))
                # print('type predictions_gan_list', type(predictions_gan_list))
                # prediction_final_list = [(x + y)/2 for x, y in zip(prediction_list[7:], predictions_gan_list)]

                
                # Trực quan hóa dự đoán và thực tế
                st.write("Đồ thị dự đoán và thực tế")
                st.line_chart(pd.DataFrame({"Mô Hình Lai Ghép": prediction_hybrid, "Thực tế": test[7:]}))
                         
                # Thông số đánh giá                
                mae, rmse, mape, cv_rmse = _model.evaluate_forecast(test[7:], prediction_hybrid)                
                data = {
                    'Metric': ['MAE', 'RMSE', 'MAPE', 'CV_RMSE'],
                    'Value': [mae, rmse, mape, cv_rmse] 
                }
                df = pd.DataFrame(data)
                st.dataframe(df)
                
            train_time = "{:.2f}".format(time.time() - start_time)  

            # st.success('Huấn luyên mô hình thành công!', icon="✅")
            # st.write('Thời gian train', train_time)
            # st.session_state.train_time = train_time
            # st.session_state.w, st.session_state.best_epoch= train
            # st.session_state.model = train
 
    #In ra các thông số của mô hình
    # try:
    #     w = st.session_state.w
    #     with stdout_redirect() as new_stdout:
    #         w.summary()
    #     model_summary = new_stdout.getvalue()
    #     st.subheader('Thông tin mô hình')
    #     st.write(model_summary[219:878])
    #     st.write('epochs tốt nhất:', st.session_state.best_epoch)
    #     st.write('thời gian train:', st.session_state.train_time)
    # except AttributeError:
    #     pass

    # #Testing
    # st.divider()
    # st.header("3. Quá trình thử nghiệm mô hình")
    # if st.button("Kiểm thử mô hình", type="primary"):
    #     try:
    #         if model == "GAN":
    #             w = tf.keras.models.load_model(f'./model/GAN_Model_{generator}_{discriminator}.h5')
    #         else:
    #             w = tf.keras.models.load_model(f'./model/{model}_Model.h5')
    #         try:
    #             with st.spinner('Mô hình đang được test, xin vui lòng đợi.'):
    #                 start_time = time.time()
    #                 predict, actual, index = eda.TestingModel(w, model)
    #                 test_time = "{:.2f}".format(time.time() - start_time)

    #                 st.session_state.test_time = test_time
    #                 st.session_state.predict = predict
    #                 st.session_state.actual = actual
    #                 st.session_state.index = index
    #                 st.success('Thử nghiệm mô hình thành công!', icon="✅")
    #         except AttributeError:
    #             st.write("không có mô hình")
    #     except AttributeError:
    #         st.write('**Vui lòng train tập dữ liệu trước khi test**')

    # #In 5 dòng đầu của dự đoán và thực tế, vẽ biểu đồ
    # try:
    #     st.subheader("")
    #     predict = st.session_state.predict
    #     actual = st.session_state.actual
    #     index = st.session_state.index

    #     dfpredict = pd.DataFrame({'Dự đoán': predict.flatten()})
    #     dfpredict = dfpredict.set_index(index)
    #     dfactual = pd.DataFrame({'Thực tế': actual.flatten()})
    #     dfactual = dfactual.set_index(index)

    #     result_table = pd.concat([dfpredict, dfactual], axis=1)

    #     st.session_state.result_table = result_table
    #     st.subheader("Thông tin kết quả")
    #     st.dataframe(result_table.style.background_gradient(axis=0), width=800)

    #     st.subheader("Biểu đồ giá thực tế và dự đoán")
    #     Plot(predict, actual, index, model)

    #     # Tính lỗi
    #     print(predict)
    #     st.subheader('Các thông số đánh giá')
    #     y_scaler = load(open('./static/y_scaler.pkl', 'rb'))
    #     print("AAA")
    #     metrics = Score(y_scaler.fit_transform(predict), y_scaler.fit_transform(actual))
    #     print(metrics)
    #     metrics.update({"Thời gian test": st.session_state.test_time})
    #     print(metrics)
    #     metric_table = pd.DataFrame(metrics, index=[model])
    #     st.session_state.metric_table = metric_table

    #     st.table(metric_table)

    # except AttributeError:
    #     predict = None
    #     actual = None


    # Lưu kết quả ra file report.xlsx
    # common_params = ["dataset_name", "model", "input_dim", "output_dim",
    #                 "split", "train_size", "test_size"]
    # common_values = [file_name, model, input_dim, output_dim, train_size, eda.X_train.size, eda.X_test.size]

    # common_meanings = ["Tên tập dữ liệu", "Tên mô hình", "Số ngày dùng để dự đoán", "Số ngày để dự đoán",
    #                 "Tỉ lệ tập train/test", "Kích thước tập train", "Kích thước tập test"]

    # extra_params = ["unit", "epoch", "batch_size"]
    # extra_values = [unit, epochs, batch_size]
    # extra_meanings = ["Số node cho hidden layer",
    #                 "Số lượng epoch cho mỗi lần train", "Số lượng batch_size cho mỗi lần epoch"]

    # params = common_params + extra_params
    # values = common_values + extra_values
    # meanings = common_meanings + extra_meanings

    # info_table = pd.DataFrame({
    #     "Tham số": params,
    #     "Giá trị": values,
    #     "Ý nghĩa": meanings
    # })

    # st.session_state.info_table = info_table
    # if st.session_state.result_table is not None:
    #     try:
    #         st.subheader("Xuất kết quả ra Excel")
    #         sheet_name = st.text_input('**Nhập tên sheet**', 'Sheet1')
    #         st.write(
    #             '**Để tránh xung đột, vui lòng đóng các cửa sổ Excel trước khi lưu.**')
    #         if st.button("Xuất kết quả ra file CSV", type="primary"):
    #             try:
    #                 SaveResult(st.session_state.result_table, st.session_state.metric_table,
    #                         st.session_state.info_table, sheet_name)
    #             except AttributeError:
    #                 st.write("error!")
    #     except AttributeError:
    #         st.write("error!")


    


