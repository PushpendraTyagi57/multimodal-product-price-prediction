
from predictor import predict_price

sample_text = """
Green Mountain Coffee Roasters Dark Magic Ground Coffee,
12 oz bag, dark roast coffee, pack of 4.
"""

result = predict_price(sample_text)

print("\n========== PREDICTION RESULT ==========")
print(result)
