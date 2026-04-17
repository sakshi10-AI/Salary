
import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder

# Load the trained model
with open('best_model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

# Load the fitted LabelEncoders
with open('label_encoders.pkl', 'rb') as le_file:
    fitted_label_encoders = pickle.load(le_file)

# Streamlit App Title
st.title('Salary Prediction App')
st.write('Enter the details below to predict the salary.')

# Input fields for features
age = st.number_input('Age', min_value=18, max_value=100, value=30)
gender = st.selectbox('Gender', list(fitted_label_encoders['Gender'].classes_))
education_level = st.selectbox('Education Level', list(fitted_label_encoders['Education Level'].classes_))
years_of_experience = st.number_input('Years of Experience', min_value=0.0, max_value=50.0, value=5.0, step=0.5)
job_title = st.text_input('Job Title', 'Software Engineer') # For Job Title, we'll handle unseen values

# Preprocess input data
def preprocess_input(age, gender, education_level, job_title, years_of_experience):
    # Create a DataFrame from input
    input_df = pd.DataFrame([{
        'Age': age,
        'Gender': gender,
        'Education Level': education_level,
        'Job Title': job_title,
        'Years of Experience': years_of_experience
    }])

    # Apply Label Encoding using the loaded encoders
    # For Job Title, handle cases where the input might not be in the fitted classes
    for col, le in fitted_label_encoders.items():
        if col == 'Job Title':
            # If job_title is not in known classes, assign a default (e.g., -1 or the mode of the training data encoding)
            # A more robust solution might involve training a new LE with all possible job titles or using one-hot encoding
            if job_title not in le.classes_:
                # Assign a common or default encoded value for unseen job titles.
                # For simplicity, we'll assign the encoded value of the mode from the original training set if we knew it.
                # Here, for demonstration, we will just use 0, but ideally, this should be handled more carefully
                # by knowing how 'unseen' values were handled during training (e.g., through OHE or specific imputation).
                # For now, if unseen, it will raise an error if transform is called with an unknown class.
                # A safer approach for `transform` with unseen values is to use `.inverse_transform(0)` or similar if appropriate
                st.warning(f"Job Title '{job_title}' not seen during training. Assigning a default encoding.")
                encoded_job_title = 0 # Defaulting to 0. This needs careful consideration based on training.
            else:
                encoded_job_title = le.transform([job_title])[0]
            input_df[col] = encoded_job_title
        else:
            input_df[col] = le.transform([input_df[col].iloc[0]])[0]

    return input_df

if st.button('Predict Salary'):
    # Preprocess the user's input
    processed_input = preprocess_input(age, gender, education_level, job_title, years_of_experience)

    # Make prediction
    prediction = model.predict(processed_input)

    st.success(f'Predicted Salary: ${prediction[0]:,.2f}')

st.markdown("""
--- 
**Note on Job Title:** For simplicity, if a Job Title entered is not recognized from the training data, it is currently assigned an encoded value of `0`. In a real-world scenario, you might want to handle unseen categorical values more robustly (e.g., using a 'Unknown' category, or more sophisticated encoding techniques like target encoding, or ensuring a comprehensive list of job titles).
""")
