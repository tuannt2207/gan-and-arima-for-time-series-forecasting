import sys
import io
import os
import streamlit as st
import pandas as pd
import openpyxl as ox
import numpy as np
import contextlib
import xlwings as xlw
from pickle import load
import win32com.client
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.metrics import mean_absolute_error, mean_squared_error

output_path = "./report/report.xlsx"

@st.cache_data
def LoadData(uploaded_file):
    df = pd.read_csv(uploaded_file)
    return df

@st.cache_data
def SaveResult(result_table, metric_table, info_table, sheet_name):
    if os.path.exists(output_path) is False:
        ox.Workbook().save(output_path)

@st.cache_data
def Mape(actual, predict):
    n = len(actual)
    mape_sum = 0.0
    
    for i in range(n):
        if actual[i] != 0: 
            mape_sum += abs((actual[i] - predict[i]) / actual[i])

    mape = (mape_sum / n) * 100
    return mape[0]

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

@contextlib.contextmanager
def stdout_redirect():
    new_target = io.StringIO()
    old_target, sys.stdout = sys.stdout, new_target
    try:
        yield new_target
    finally:
        sys.stdout = old_target

def ClearCache():
    st.session_state.clear()