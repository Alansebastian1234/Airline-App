import streamlit as st
import pickle
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

st.title('✈️ Airline Customer Satisfaction Predictor') 
st.image('airline.jpg')
st.write("This app uses multiple inputs to predict the satisfaction of an airline customer.")

# Sidebar inputs
st.sidebar.header('**Enter your profile details**')

customer_type = st.sidebar.selectbox('Customer Type', options=['Loyal Customer', 'Disloyal Customer'])
type_of_travel = st.sidebar.selectbox('Type of Travel', options=['Business Travel', 'Personal Travel'])
class_ = st.sidebar.selectbox('Class', options=['Eco', 'Eco Plus', 'Business'])
age = st.sidebar.number_input('Age', min_value=1, step=1)

flight_distance = st.sidebar.number_input('Flight Distance', min_value=0, step=1)
departure_delay_in_minutes = st.sidebar.number_input('Departure Delay', min_value=0, step=1)
arrival_delay_in_minutes = st.sidebar.number_input('Arrival Delay', min_value=0, step=1)

seat_comfort = st.sidebar.number_input('Seat Comfort', 1, 5, 1)
food_and_drink = st.sidebar.number_input('Food and Drink', 1, 5, 1)
inflight_wifi_service = st.sidebar.number_input('Inflight Wifi Service', 1, 5, 1)
inflight_entertainment = st.sidebar.number_input('Inflight Entertainment', 1, 5, 1)
online_support = st.sidebar.number_input('Online Support', 1, 5, 1)
ease_of_online_booking = st.sidebar.number_input('Ease of Online Booking', 1, 5, 1)
on_board_service = st.sidebar.number_input('On-board Service', 1, 5, 1)
leg_room_service = st.sidebar.number_input('Leg Room Service', 1, 5, 1)
baggage_handling = st.sidebar.number_input('Baggage Handling', 1, 5, 1)
checkin_service = st.sidebar.number_input('Checkin Service', 1, 5, 1)
cleanliness = st.sidebar.number_input('Cleanliness', 1, 5, 1)
online_boarding = st.sidebar.number_input('Online Boarding', 1, 5, 1)
departure_arrival_time_convenient = st.sidebar.number_input('Convenient Time', 1, 5, 1)
gate_location = st.sidebar.number_input('Gate Location', 1, 5, 1)
on_board_service = st.sidebar.number_input('On Board Service', 1, 5, 1)

# Load data for encoding reference
default_df = pd.read_csv('airline.csv').dropna().reset_index(drop=True)
encode_df = default_df.copy().drop(columns=['satisfaction'])

# Add user input as a new row
encode_df.loc[len(encode_df)] = [
    customer_type, 
    age, 
    type_of_travel, 
    class_, 
    flight_distance, 
    seat_comfort, 
    departure_arrival_time_convenient, 
    food_and_drink, 
    gate_location, 
    inflight_wifi_service, 
    inflight_entertainment, 
    online_support, 
    ease_of_online_booking, 
    on_board_service, 
    leg_room_service, 
    baggage_handling, 
    checkin_service, 
    cleanliness, 
    online_boarding, 
    departure_delay_in_minutes, 
    arrival_delay_in_minutes
]

# Encode categorical features
encode_dummy_df = pd.get_dummies(encode_df)
user_encoded_df = encode_dummy_df.tail(1)

# Load trained model
with open('decision_tree_airline.pickle', 'rb') as dt_pickle:
    clf = pickle.load(dt_pickle)

# Align user data to model features
user_encoded_df = user_encoded_df.reindex(columns=clf.feature_names_in_, fill_value=0)

# --- PREDICTION BUTTON LOGIC ---
predict_button = st.button("🔮 Predict Satisfaction")

if predict_button:
    # Predict class and probability
    y_test_pred_proba = clf.predict_proba(user_encoded_df)
    confidence = y_test_pred_proba[0][1] * 100  # probability of class 1 (satisfied)
    y_test_pred = clf.predict(user_encoded_df)[0]

    # Display results
    st.subheader("Prediction Result")
    st.success(y_test_pred.title())
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Demographic comparison
    st.subheader("Demographic Summary")
    st.write(
        f"**Age:** {age} years\n\n"
        f"**Type of Travel:** {type_of_travel}\n\n"
        f"**Class:** {class_}"
    )

else:
    st.info("ℹ️ Please fill out the survey form in the sidebar and click **Predict** to see the satisfaction prediction.")
