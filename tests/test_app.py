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


def test_home_ownership_choices_match_model_columns():
    for choice in ("Own Home", "Home Mortgage"):
        assert choice in app.X.columns


def test_home_ownership_changes_prediction():
    args = (80000, 1500, 12, 8, 20000, 5, "Linear Regression")
    own = app.predict_credit_limit("Own Home", *args)
    rent = app.predict_credit_limit("Rent", *args)
    assert own != rent


def test_decimal_and_comma_amounts_are_accepted():
    result = app.credit_calculate("80,000", "1500.50", "20000.75", 8, 12, 5, "Rent", "Linear Regression")
    assert result.startswith("Estimated Credit Limit:")


def test_non_numeric_amount_gives_a_message_not_a_crash():
    result = app.credit_calculate("lots", "1500", "20000", 8, 12, 5, "Rent", "Linear Regression")
    assert "Please enter numbers" in result


def test_prediction_error_message_is_returned_not_rounded():
    result = app.credit_calculate("80000", "1500", "20000", 8, 12, 5, "Rent", "No Such Model")
    assert result == "Error in prediction. Check model and inputs."
