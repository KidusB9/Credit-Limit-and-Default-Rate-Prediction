import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # app.py reads ./dataset/credit_score_predict.csv

import app  # noqa: E402


def test_features_are_in_the_order_the_prediction_fills_them():
    assert list(app.X.columns[:6]) == [
        "Annual_income", "Monthly_Debt", "Years_of_Credit_History",
        "Number_of_Open_Accounts", "Current_Credit_Balance", "refined_jobYears",
    ]


@pytest.mark.parametrize("model_choice", list(app.models))
def test_every_model_gives_a_non_negative_limit(model_choice):
    limit = app.predict_credit_limit("Rent", 80000, 1500, 12, 8, 20000, 5, model_choice)
    assert limit >= 0
