import plotly.graph_objects as go
import streamlit as st
import pandas as pd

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
    
def plot_prediction(predict, actual):
    """
        Plots the predicted and actual values as a line chart.

        Args:
            predict (np.ndarray): The predicted values.
            actual (np.ndarray): The actual values.

        Returns:
            None
    """
    df = pd.DataFrame({"Dự đoán": predict, "Thực Tế": actual})    
    st.line_chart(df, use_container_width=True)