import plotly.graph_objects as go
import streamlit as st
import pandas as pd
import numpy as np

def plot_train_test_data(train, test):
    """
        Plots the number of observations in the training and test sets.

        Args:
            train (pd.DataFrame): The training data.
            test (pd.DataFrame): The test data.

        Returns:
            None
    """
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
    
def plot_prediction(predict, actual, index):
    """
        Plots the predicted and actual values as a line chart.

        Args:
            predict (np.ndarray): The predicted values.
            actual (np.ndarray): The actual values.

        Returns:
            None
    """
    predict = np.array(predict)
    actual = np.array(actual)
    
    predict = predict.reshape(-1)
    actual = actual.reshape(-1)
    
    # print("test visualization", type(actual))
    # print("predict visualization", type(predict))
    # print("test visualization", len(actual))
    # print("predict visualization", len(predict))
    
    df = pd.DataFrame({"Dự đoán": predict, "Thực Tế": actual}, index=index)    
    st.line_chart(df, use_container_width=True)
    
def display_best_info(best_epoch, best_lr, best_bs):
    """
    Hiển thị thông tin về best epoch, best learning rate và best batch size.
    
    Parameters:
        best_epoch (int): Giá trị của best epoch.
        best_lr (float): Giá trị của best learning rate.
        best_bs (int): Giá trị của best batch size.
    """
    st.title('Thông tin tốt nhất')
    st.write(f"Epoch tốt nhất: {best_epoch}")
    st.write(f"Learning Rate tốt nhất: {best_lr}")
    st.write(f"Batch Size tốt nhất: {best_bs}")
