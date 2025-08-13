# -*- coding: utf-8 -*-
"""
Created on Fri Aug  8 20:55:39 2025

@author: ZEBRONIC
"""

import numpy as np
import pickle
import streamlit as st

#loading the saved model
loaded_model = pickle.load(open('D:/Mansi Document/diabetes prediction/trained_model.sav', 'rb'))

#creating a function for prediction

def diabetes_prediction(input_data):
    
    
    # changing the input_data to numpy array
    input_data_as_numpy_array = np.asarray(input_data)
    
    # reshape the array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)
    
    prediction = loaded_model.predict(input_data_reshaped)
    print(prediction)
   
    if (prediction[0] == 0):
        return'The person is not diabetic'
    else:
        return'The person is diabetic'
        
        

def main():
    # Giving a title
    st.title('Diabetes Prediction Web App')

    # Getting the input from user
    Pregnancies = st.text_input('Number of Pregnancies')
    Glucose = st.text_input('Glucose level')
    BloodPressure = st.text_input('Blood Pressure value')
    SkinThickness = st.text_input('Skin Thickness value')
    Insulin = st.text_input('Insulin level')
    BMI = st.text_input('BMI value')
    DiabetesPedigreeFunction = st.text_input('Diabetes Pedigree Function value')
    Age = st.text_input('Age of Person')

    diagnosis = ''  # Variable to store the result

    # Creating a button for prediction
    if st.button('Diabetes Test Result'):
        try:
            # Convert inputs to float
            input_data = [float(Pregnancies), float(Glucose), float(BloodPressure),
                          float(SkinThickness), float(Insulin), float(BMI),
                          float(DiabetesPedigreeFunction), float(Age)]

            # Call the prediction function
            diagnosis = diabetes_prediction(input_data)

            # Display the result
            st.success(diagnosis)

        except ValueError:
            st.error("Please enter valid **numeric** values for all fields.")

    
    
    
if __name__ == '__main__':
    main()
    

    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    