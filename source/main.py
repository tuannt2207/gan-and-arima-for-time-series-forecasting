import time
import os
import xlwings as xlw
import win32com.client
import openpyxl as ox
import pickle
import pandas as pd
import streamlit as st
import tensorflow as tf
from data import DataProcessor
from model import ArimaModel, Model, GAN
from hybrid import Hybrid
from visualization import plot_train_test_data, plot_prediction
from utils import ClearCache, LoadData, Score, stdout_redirect

st.set_page_config(
    page_title="GAN",
    page_icon="",
)

st.write("# Dự Báo Dữ Liệu Chuỗi Thời Gian Sử Dụng Mô Hình Lai Ghép GAN Và ARIMA")
st.divider()
st.sidebar.write("# Thiết lập mô hình")

# Global variables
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
epoch = None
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


# Export to excel
@st.cache_data
def SaveResult(result_table, metric_table, info_table, sheet_name):
    if os.path.exists(output_path) is False:
        ox.Workbook().save(output_path)

    try:
        temp_output_path = "temp_output.xlsx"
        with pd.ExcelWriter(temp_output_path, engine="xlsxwriter") as writer:
            worksheet = writer.book.add_worksheet(sheet_name)
            metric_table.to_excel(writer, sheet_name=sheet_name)
            info_table.to_excel(writer, sheet_name=sheet_name, index=False, startrow=7)
            result_table.to_excel(writer, sheet_name=sheet_name, startcol=8)
            workbook = writer.book

            header_format = workbook.add_format(
                {
                    "bold": True,
                    "bg_color": "green",
                    "color": "white",
                    "border": 1,
                    "align": "center",
                    "valign": "vcenter",
                }
            )
            worksheet.conditional_format(
                "A1:K1",
                {
                    "type": "cell",
                    "criteria": "!=",
                    "value": '""',
                    "format": header_format,
                },
            )

            border_format = workbook.add_format(
                {"border": 1, "align": "center", "valign": "vcenter"}
            )
            worksheet.conditional_format(
                "A2:Z1000", {"type": "no_blanks", "format": border_format}
            )

            empty_format = workbook.add_format(
                {"text_wrap": True, "align": "center", "valign": "vcenter"}
            )
            worksheet.write_blank("A1", None, empty_format)

            worksheet.merge_range("A7:C7", "Thông tin mô hình", header_format)

            center_format = workbook.add_format(
                {"align": "center", "valign": "vcenter"}
            )

            worksheet.set_column(
                "B:B", None, center_format, {"first_row": 5, "last_row": 16}
            )

            worksheet.autofit()

        with xlw.Book(temp_output_path) as source_wb, xlw.Book(
            output_path
        ) as target_wb:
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

        st.write(f"**Kết quả đã được lưu trong report/output sheet {sheet_name}**")
    except (PermissionError, NameError) as error:
        st.write("**Không thể lưu, vui lòng đóng ứng dụng Excel đang mở**")


# Sidebar
# Select model from the list

model = (
    st.sidebar.selectbox(
        "**Chọn mô hình để dự đoán:**",
        ["RNN", "LSTM", "BiLSTM", "GRU", "FFNN", "GAN", "Hybrid", "ARIMA"],
        on_change=ClearCache,
    )
    .lstrip("*")
    .rstrip("*")
)

if model == "GAN":
    col01, col02 = st.sidebar.columns(2)
    with col01:
        generator = (
            st.selectbox(
                "**Chọn Generator:**", ["RNN", "GRU", "FFNN"], on_change=ClearCache
            )
            .lstrip("*")
            .rstrip("*")
        )
    with col02:
        discriminator = (
            st.selectbox(
                "**Chọn Discriminator:**", ["RNN", "GRU", "FFNN"], on_change=ClearCache
            )
            .lstrip("*")
            .rstrip("*")
        )

if model == "Hybrid":
    hybrid_method = (
        st.sidebar.selectbox(
            "**Chọn phương pháp lai ghép:**",
            ["Tuần tự cộng", "Tuần tự nhân", "Song song"],
            on_change=ClearCache,
        )
        .lstrip("*")
        .rstrip("*")
    )

    col01, col02 = st.sidebar.columns(2)
    with col01:
        generator = (
            st.selectbox(
                "**Chọn Generator:**", ["RNN", "GRU", "FFNN"], on_change=ClearCache
            )
            .lstrip("*")
            .rstrip("*")
        )
    with col02:
        discriminator = (
            st.selectbox(
                "**Chọn Discriminator:**", ["RNN", "GRU", "FFNN"], on_change=ClearCache
            )
            .lstrip("*")
            .rstrip("*")
        )

    list_hybrid_method = {
        "Tuần tự cộng": "AddModel",
        "Tuần tự nhân": "MultiplyModel",
        "Song song": "ParallelModel",
    }

    hybrid_method = list_hybrid_method[hybrid_method]


# Select input length
col11, col21 = st.sidebar.columns(2)
with col11:
    input_dim = st.number_input(
        "**Số ngày dùng để dự đoán:**",
        value=7,
        step=1,
        min_value=1,
        on_change=ClearCache,
    )

with col21:
    output_dim = st.number_input(
        "**Số ngày muốn dự đoán:**", value=1, step=1, min_value=1, on_change=ClearCache
    )

# Select train/test rate
train_size = st.sidebar.slider("**Tỉ lệ training**", 1, 99, 80)
split_ratio = train_size / 100

# Select epoch and batch size
col13, col23 = st.sidebar.columns(2)
with col13:
    epochs = st.number_input(
        "**SL Epoch**", value=165, step=1, min_value=1, on_change=ClearCache
    )
with col23:
    batch_size = st.number_input(
        "**SL Batch Size**", value=128, step=1, min_value=1, on_change=ClearCache
    )

# Select learning rate and activation function
col14, col24 = st.sidebar.columns(2)
with col14:
    learning_rate = st.number_input(
        "**Chọn Learning Rate**",
        value=0.0001,
        step=0.00005,
        min_value=0.0,
        format="%.5f",
    )

with col24:
    activation = st.selectbox(
        "**Chọn Activation funcion**",
        ("relu", "sigmoid", "tanh", "leaky_relu"),
        on_change=ClearCache,
    )

# Body
# Upload file
st.header("Dữ liệu")
uploaded_file = st.file_uploader("Chọn tệp dữ liệu", type=["csv"], on_change=ClearCache)

if uploaded_file is not None:
    file_name = uploaded_file.name

    list_data_name = {
        "1_weather.csv": "weather",
        "3_Gold_Price.csv": "goldPrice",
        "8_DauTho Historical Data.csv": "DauTho",
        "9_monthly-beer-production-in-austr.csv": "monthly_beer_production",
    }

    data_name = list_data_name[file_name]

    df = LoadData(uploaded_file)
    dataProcessor = DataProcessor()
    arimaModel = ArimaModel()

    if data_name == "weather":
        selected_province = st.selectbox("Choose province:", df["province"].unique())
        df = df[df["province"] == selected_province]

        df = df.drop(columns=["province"])

    data = dataProcessor.preprocess_data(df)
    _hybrid = Hybrid()

    # Data Information
    st.subheader("Thông tin tập dữ liệu ")
    st.dataframe(data, width=800)

    # Data Visualization
    st.subheader("Biểu đồ đường tập dữ liệu ")
    column_names = data.columns.tolist()
    selected_predict_column_name = st.selectbox("**Choose a column**", column_names)
    st.line_chart(data=data, y=selected_predict_column_name)

    # Filter Data
    data = data[selected_predict_column_name]

    # Data Normalization
    scale_data, scaler = dataProcessor.normalize_data(data.tolist())

    # Train/Test Data
    train, test = dataProcessor.split_train_test(scale_data, split_ratio)
    plot_train_test_data(train, test)

    # Get Index Train/Test Data
    train_index, test_index = dataProcessor.get_index(data, split_ratio, input_dim)

    # Validate Data
    validate_len = int(len(train) * 0.8)
    train, validate = train[:validate_len], train[validate_len:]

    # Create Object Model
    _model = Model(train, test, validate, input_dim)

    # Optimize
    if model == "Hybrid" and hybrid_method != "ParallelModel":
        st.divider()
        st.header("Quá trình Optimize")
        if st.button("Optimize", type="primary"):
            with st.spinner("Mô hình đang được optimize, xin vui lòng đợi."):
                start_time = time.time()

                if hybrid_method == "AddModel":
                    train = _hybrid.TrainAddModel(
                        input_dim,
                        output_dim,
                        epochs,
                        batch_size,
                        learning_rate,
                        train,
                        test,
                        validate,
                        hybrid_method,
                        data_name,
                        type_generator=generator,
                        type_discriminator=discriminator,
                        isOptimal=True,
                    )

                elif hybrid_method == "MultiplyModel":
                    train = _hybrid.TrainMultiModel(
                        input_dim,
                        output_dim,
                        epochs,
                        batch_size,
                        learning_rate,
                        train,
                        test,
                        validate,
                        hybrid_method,
                        data_name,
                        type_generator=generator,
                        type_discriminator=discriminator,
                        isOptimal=True,
                    )

                st.success("Optimize thành công!", icon="✅")

                optimize_time = "{:.2f}".format(time.time() - start_time)
                st.write("Thời gian optimize", optimize_time)

    if model == "GAN":
        st.divider()
        st.header("Quá trình Optimize")
        if st.button("Optimize", type="primary"):
            with st.spinner("Mô hình đang được optimize, xin vui lòng đợi."):
                start_time = time.time()

                train = _model.GAN_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                    type_generator=generator,
                    type_discriminator=discriminator,
                    optimize=True,
                )

                st.success("Optimize thành công!", icon="✅")

                optimize_time = "{:.2f}".format(time.time() - start_time)
                st.write("Thời gian optimize", optimize_time)

    # Training
    if "w" not in st.session_state:
        st.session_state.w = None
    st.divider()
    st.header("Quá trình huấn luyện mô hình")
    if st.button("Huấn luyện Mô Hình", type="primary"):
        with st.spinner("Mô hình đang được huấn luyện, xin vui lòng đợi."):
            start_time = time.time()

            if model == "RNN":
                train = _model.RNN_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                )
            elif model == "LSTM":
                train = _model.LSTM_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                )
            elif model == "BiLSTM":
                train = _model.BiLSTM_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                )
            elif model == "GRU":
                train = _model.GRU_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                )
            elif model == "FFNN":
                train = _model.FFNN_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                )
            elif model == "GAN":
                train = _model.GAN_Model(
                    data_name,
                    input_dim,
                    output_dim,
                    feature_size=1,
                    epochs=epochs,
                    batch_size=batch_size,
                    activation=activation,
                    learning_rate=learning_rate,
                    type_generator=generator,
                    type_discriminator=discriminator,
                    optimize=False,
                )
            elif model == "ARIMA":
                train = _hybrid.TrainArima(train)
            elif model == "Hybrid":
                if hybrid_method == "AddModel":
                    train = _hybrid.TrainAddModel(
                        input_dim,
                        output_dim,
                        epochs,
                        batch_size,
                        learning_rate,
                        train,
                        test,
                        validate,
                        hybrid_method,
                        data_name,
                        type_generator=generator,
                        type_discriminator=discriminator,
                    )

                elif hybrid_method == "MultiplyModel":
                    train = _hybrid.TrainMultiModel(
                        input_dim,
                        output_dim,
                        epochs,
                        batch_size,
                        learning_rate,
                        train,
                        test,
                        validate,
                        hybrid_method,
                        data_name,
                        type_generator=generator,
                        type_discriminator=discriminator,
                    )

                elif hybrid_method == "ParallelModel":
                    train = _hybrid.TrainParallelModel(
                        train,
                        data_name,
                        type_generator=generator,
                        type_discriminator=discriminator,
                    )

            train_time = "{:.2f}".format(time.time() - start_time)
            if model == "Hybrid":
                if hybrid_method == "ParallelModel":
                    st.session_state.w = train
                else:
                    st.session_state.w, st.session_state.best_epoch = train
            elif model == "ARIMA":
                pass
            else:
                st.session_state.w, st.session_state.best_epoch = train
            st.session_state.train_time = train_time

    if model == "ARIMA" and "train_time" in st.session_state:
        st.success("Huấn luyện mô hình thành công!", icon="✅")
        st.write("Thời gian train", st.session_state.train_time)
    elif st.session_state.w is not None:
        st.success("Huấn luyện mô hình thành công!", icon="✅")
        st.write("Thời gian train", st.session_state.train_time)
        try:
            w = st.session_state.w
            with stdout_redirect() as new_stdout:
                w.summary()
            model_summary = new_stdout.getvalue()
            st.subheader("Thông tin mô hình")
            st.write(model_summary[219:878])
            st.write("epochs tốt nhất:", st.session_state.best_epoch)
            st.write("thời gian train:", st.session_state.train_time)
        except AttributeError:
            pass

    # Testing
    st.divider()
    st.header("Quá trình kiểm thử mô hình")
    if st.button("Kiểm thử mô hình", type="primary"):
        with st.spinner("Mô hình đang được kiểm thử, xin vui lòng đợi."):
            try:
                start_time = time.time()
                try:
                    if model == "GAN":
                        ganModel = tf.keras.models.load_model(
                            f"./model/GAN_Model_{generator}_{discriminator}_{data_name}.h5"
                        )
                        predict = _model.testing_model(ganModel, test, input_dim, model)
                    elif model == "ARIMA":
                        with open("./model/Arima_Model.pkl", "rb") as pkl:
                            p, d, q = pickle.load(pkl).order
                            _, _, predict = arimaModel.TestArimaModel(
                                test, train, p, d, q
                            )
                    elif model == "Hybrid":
                        # p, d, q = _hybrid.TrainArima(train)
                        with open("./model/Arima_Model.pkl", "rb") as pkl:
                            p, d, q = pickle.load(pkl).order
                        if hybrid_method == "ParallelModel":
                            ganModel = tf.keras.models.load_model(
                                f"./model/GAN_Model_{generator}_{discriminator}_{data_name}.h5"
                            )
                        else:
                            ganModel = tf.keras.models.load_model(
                                f"./model/GAN_With_Arima_{hybrid_method}_{generator}_{discriminator}_{data_name}.h5"
                            )
                        predict = _hybrid.TestHybridModel(
                            test, train, input_dim, p, d, q, ganModel, hybrid_method
                        )
                    else:
                        deepModel = tf.keras.models.load_model(
                            f"./model/{model}_Model_{data_name}.h5"
                        )
                        predict = _model.testing_model(
                            deepModel, test, input_dim, model
                        )

                except:
                    st.error("Không có mô hình")
                    st.stop()

                test_time = "{:.2f}".format(time.time() - start_time)

                st.session_state.test_time = test_time
                st.session_state.predict = predict
                st.success("Thử nghiệm mô hình thành công!", icon="✅")
                st.write("Thời gian test", test_time)

                # Denormalize data
                denormalized_test = dataProcessor.denormalize_data(test, scaler)
                denormalized_predict = dataProcessor.denormalize_data(predict, scaler)

                dfpredict = pd.DataFrame({'Dự đoán': denormalized_predict})
                dfactual = pd.DataFrame({'Thực tế': denormalized_test})

                result_table = pd.concat([dfpredict, dfactual], axis=1)
                print("result_table", result_table)
                st.session_state.result_table = result_table
                # Visualization of predict and actual values
                st.subheader("Đồ thị dự đoán và thực tế")
                if model == "ARIMA":
                    plot_prediction(
                        denormalized_predict[input_dim:],
                        denormalized_test[input_dim:],
                        test_index,
                    )
                else:
                    plot_prediction(
                        denormalized_predict, denormalized_test[input_dim:], test_index
                    )

                # Evaluate forecast
                if model == "ARIMA":
                    mae, rmse, mape, cv_rmse = _model.evaluate_forecast(
                        test[input_dim:], predict[input_dim:]
                    )
                else:
                    mae, rmse, mape, cv_rmse = _model.evaluate_forecast(
                        test[input_dim:], predict
                    )
                data = {
                    "Metric": ["MAE", "RMSE", "MAPE", "CV_RMSE"],
                    "Value": [mae, rmse, mape, cv_rmse],
                }
                metric_table = pd.DataFrame(data)
                st.subheader("Thông số đánh giá")
                st.dataframe(metric_table)
                st.session_state.metric_table = metric_table
            except:
                st.error("**Vui lòng train tập dữ liệu trước khi test**")

    # Save to file report.xlsx
    common_params = [
        "dataset_name",
        "model",
        "input_dim",
        "output_dim",
        "split",
        "train_size",
        "test_size",
    ]
    common_values = [
        file_name,
        model,
        input_dim,
        output_dim,
        train_size,
        len(train),
        len(test),
    ]

    common_meanings = [
        "Tên tập dữ liệu",
        "Tên mô hình",
        "Số ngày dùng để dự đoán",
        "Số ngày để dự đoán",
        "Tỉ lệ tập train/test",
        "Kích thước tập train",
        "Kích thước tập test",
    ]

    extra_params = ["unit", "epoch", "batch_size"]
    extra_values = [unit, epochs, batch_size]
    extra_meanings = [
        "Số node cho hidden layer",
        "Số lượng epoch cho mỗi lần train",
        "Số lượng batch_size cho mỗi lần epoch",
    ]

    params = common_params + extra_params
    values = common_values + extra_values
    meanings = common_meanings + extra_meanings

    info_table = pd.DataFrame(
        {"Tham số": params, "Giá trị": values, "Ý nghĩa": meanings}
    )

    st.session_state.info_table = info_table
    if st.session_state.info_table is not None:
        try:
            st.subheader("Xuất kết quả ra Excel")
            sheet_name = st.text_input("**Nhập tên sheet**", "Sheet1")
            st.write(
                "**Để tránh xung đột, vui lòng đóng các cửa sổ Excel trước khi lưu.**"
            )
            if st.button("Xuất kết quả ra file CSV", type="primary"):
                try:
                    SaveResult(
                        st.session_state.result_table,
                        st.session_state.metric_table,
                        st.session_state.info_table,
                        sheet_name,
                    )
                except AttributeError:
                    st.write("error!")
        except AttributeError:
            st.write("error!")
