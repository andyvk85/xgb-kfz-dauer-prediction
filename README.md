# 🚗 Predicting Auto Shop Repair Durations

## 📌 Project Overview
Imagine walking into a car repair shop and asking, *"How long will this take?"* Usually, you get a rough guess. This project aims to replace that guesswork with data-driven precision. 

By analyzing historical repair data, we built a Machine Learning model that predicts exactly how many minutes a mechanic will need to complete a specific job. This helps workshops schedule their days better and drastically improves customer satisfaction by providing accurate wait times.

## 🧠 The Machine Learning Problem
In Machine Learning terms, this is a **Supervised Regression** problem. 
* **Supervised:** We train the AI using historical data where the "answer" (the actual time a repair took) is already known.
* **Regression:** Our goal is to predict a continuous, specific number (e.g., 125.8 minutes) rather than a category (like "Pass" or "Fail").

## 📊 The Dataset
Because real workshop data is strictly confidential, we generated a highly realistic synthetic dataset of 5,000 past repair jobs. 

The data factors in real-world logic. For example: older cars take longer to fix, highly experienced mechanics work faster, complex jobs add time, and people are a little slower at the end of the day or on Monday mornings!

Here is a snapshot of our generated historical data:

| job_type | car_age_years | mileage_km | mechanic | mechanic_experience_years | hour_of_day | day_of_week | is_complex_job | duration_minutes (Target) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| tire_replacement | 4.3 | 181,578 | A | 9.6 | 16 | 0 (Mon) | 0 | **78.7** |
| brake_repair | 13.2 | 179,253 | B | 19.2 | 13 | 4 (Fri) | 0 | **92.5** |
| tire_replacement | 15.3 | 54,660 | D | 3.0 | 16 | 2 (Wed) | 1 | **112.4** |

## 🛠️ The Solution: XGBoost
To solve this, we used **XGBoost** (Extreme Gradient Boosting). 

**Why XGBoost?** If you were trying to guess the weight of a car, you might ask one mechanic. But if you ask 100 mechanics and average their guesses, you'll be incredibly accurate. XGBoost works similarly. It creates hundreds of small, simple models (decision trees) that each make a guess. More importantly, each new tree specifically focuses on correcting the mistakes of the previous ones. 

We wrapped this inside a **Scikit-Learn Pipeline**. This is an industry best practice that ensures any new data fed into the system is automatically cleaned and formatted properly before a prediction is made.

## 🎯 How Accurate Is It?
We tested our model by hiding the "true" durations of 20% of our data, asking the model to guess, and comparing the results.

* **Mean Absolute Error (MAE): 8.39 minutes** * **Root Mean Squared Error (RMSE): 10.49 minutes**

**In plain English:** When a customer brings in their car, our model's time estimate is, on average, only off by about 8 to 10 minutes!

## 🚀 Live Prediction Example
Let's look at how the system behaves when a brand new customer walks in the door today:

**The Scenario:**
A customer brings in an 8-year-old car with 120,000 km on it for a **Complex Brake Repair**. It's Wednesday at 10:00 AM, and Mechanic 'B' (who has 5 years of experience) is assigned the job. 

**What the AI sees:**
```json
{
  "job_type": "brake_repair",
  "car_age_years": 8.0,
  "mileage_km": 120000,
  "mechanic": "B",
  "mechanic_experience_years": 5.0,
  "hour_of_day": 10,
  "day_of_week": 2,
  "is_warranty_job": 0,
  "is_complex_job": 1
}
```

**The Prediction:**
> **Predicted Repair Duration: 125.8 minutes**

Instead of telling the customer "It'll take a couple of hours," the shop manager can confidently say, "Your car will be ready in just over two hours," and perfectly schedule their next appointment.